"""Queries: checking them against the schema and evaluating them one range of a segment at a time."""

from __future__ import annotations

import heapq
from abc import ABC, abstractmethod
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterable, Iterator, Sequence

from .analysis import Analyzer
from .api import K1, Bool, Keyword, Number, Phrase, Query, QueryError, Range, Sort, Term, Text
from .blocks import RANGE
from .bm25 import best_norm, norm
from .phrase import phrase_frequency
from .postings import FAN, Pairs, TermPostings
from .sorting import Rank, SortKey
from .stats import Stats
from .view import Reading, View

Matches = dict[int, float]
"""Document number to weight."""

Evaluate = Callable[[View, int], Matches]
"""The matches of the query in a range of a view, found once per call."""

Found = tuple[int, int, float]
"""Number of the view, document and weight."""


def check_query(analyzer: Analyzer, query: Query) -> None:
    if isinstance(query, Bool):
        for clause in (*query.must, *query.should, *query.must_not, *query.filter):
            check_query(analyzer, clause)
        return
    if not isinstance(query, Term | Phrase | Range):
        raise QueryError(f"not a query: {query!r}")
    spec = analyzer.fields.get(query.field)
    wanted = Number if isinstance(query, Range) else (Text, Keyword)
    if not isinstance(spec, wanted):
        raise QueryError(f"unknown field or wrong kind: {query.field!r}")
    if isinstance(query, Phrase) and query.slop < 0:
        raise QueryError("slop must not be negative")


def check_sort(analyzer: Analyzer, sort: Sort) -> None:
    field, direction = sort
    if not isinstance(analyzer.fields.get(field), Number):
        raise QueryError(f"not a number field: {field!r}")
    if direction not in ("asc", "desc"):
        raise QueryError(f"not a direction: {direction!r}")


Spot = tuple[int, int]
"""A place to look for matches in a segment: level and number in a tree over its ranges. At level 0 it is
one range."""


class Node(ABC):
    """A checked query, prepared for the statistics of one searcher."""

    @abstractmethod
    def candidates(self, view: View) -> Iterable[int]:
        """The ranges in which the query might match."""

    @abstractmethod
    def can_match(self, view: View, r: int) -> bool:
        """This decodes nothing and looks at one range only."""

    @abstractmethod
    def ceiling(self, view: View, r: int) -> float:
        """No document of the range weighs more; only for a range in which the query can match."""

    @abstractmethod
    def matches(self, at: Reading) -> Matches:
        """The live documents of the range that match."""

    def ranges(self, view: View) -> list[int]:
        """The ranges in which the query can match, ascending."""
        return [r for r in sorted(self.candidates(view)) if self.can_match(view, r)]

    def found(self, view: View) -> list[int]:
        """All matching documents of a segment."""
        return [doc for r in self.ranges(view) for doc in self.matches(Reading(view, r))]

    # For the search by number: walking the order of the field costs what comes before the last hit. A query
    # whose matches can be listed for less than that says how many there are at most, and lists them.

    def size(self, view: View) -> int | None:
        """A bound on the matches of the segment, or None if there is no cheap way to find them."""
        return None

    def weigh(self, view: View, doc: int, evaluate: Evaluate) -> float | None:
        """The weight of a live document, None if it does not match."""
        return evaluate(view, doc // RANGE).get(doc)

    def first(
        self, views: Sequence[View], key: SortKey, start: Rank | None, limit: int, evaluate: Evaluate
    ) -> list[Found]:
        """The first matches behind ``start``, in the order of the ranking. Only if `size` is not None."""
        raise NotImplementedError

    # The tree for the search by score. Without one of its own a query offers every range that can match.

    def tops(self, view: View) -> list[Spot]:
        return [(0, r) for r in self.ranges(view)]

    def bound(self, view: View, spot: Spot) -> tuple[float, int]:
        """A weight that nothing at the spot exceeds, and the first range there."""
        r = spot[1]
        return self.ceiling(view, r), r

    def below(self, view: View, spot: Spot) -> list[Spot]:
        """The spots that make up one of a level above 0."""
        raise NotImplementedError


class _TermNode(Node):
    def __init__(self, stats: Stats, field: str, term: str) -> None:
        self._field = field
        self._term = term
        self._frequency = stats.frequency(field, term)
        self._idf = stats.idf(field, term)
        self._average = stats.field(field)[1]

    def _info(self, view: View) -> TermPostings | None:
        return view.segment.info(self._field, self._term)

    def candidates(self, view: View) -> Iterable[int]:
        info = self._info(view)
        return () if info is None else info.ranges

    def can_match(self, view: View, r: int) -> bool:
        info = self._info(view)
        return info is not None and r in info.pairs and view.has_live(r)

    def ceiling(self, view: View, r: int) -> float:
        info = self._info(view)
        assert info is not None
        return self._bound_of(info.pairs[r])

    def _bound_of(self, pairs: Pairs) -> float:
        if not self._frequency:
            return 0.0  # only deleted documents have the term
        return self._idf * best_norm(*pairs, self._average)

    def tops(self, view: View) -> list[Spot]:
        info = self._info(view)
        if info is None or not self._frequency:
            return []
        level = len(info.levels) - 1
        return [(level, number) for number in range(len(info.levels[level]))]

    def bound(self, view: View, spot: Spot) -> tuple[float, int]:
        info = self._info(view)
        assert info is not None
        level, number = spot
        return self._bound_of(info.levels[level][number]), info.ranges[number * FAN**level]

    def below(self, view: View, spot: Spot) -> list[Spot]:
        info = self._info(view)
        assert info is not None
        level, number = spot
        end = min(FAN * (number + 1), len(info.levels[level - 1]))
        return [(level - 1, child) for child in range(FAN * number, end)]

    def size(self, view: View) -> int | None:
        info = self._info(view)
        return 0 if info is None else RANGE * len(info.ranges)

    def first(
        self, views: Sequence[View], key: SortKey, start: Rank | None, limit: int, evaluate: Evaluate
    ) -> list[Found]:
        # The blocks, by the first document of their range that could be a hit; so that only ranges are
        # decoded that have a document which does not come behind the last hit.
        queue = []
        for view in views:
            info = self._info(view)
            for r in () if info is None else info.ranges:
                ranks = [key.of(view, doc) for doc in view.docs(r)]
                if start is not None:
                    ranks = [rank for rank in ranks if rank > start]
                if ranks:
                    queue.append((min(ranks), view.number, r))
        queue.sort()
        best: list[tuple[tuple[int, int, int], int, int, float]] = []  # a heap, the worst hit first
        for nearest, number, r in queue:
            if len(best) == limit and _negated(nearest) < best[0][0]:
                break
            view = views[number]
            for doc, weight in evaluate(view, r).items():
                rank = key.of(view, doc)
                if start is None or rank > start:
                    item = (_negated(rank), number, doc, weight)
                    if len(best) < limit:
                        heapq.heappush(best, item)
                    else:
                        heapq.heappushpop(best, item)
        return [(number, doc, weight) for _, number, doc, weight in sorted(best, reverse=True)]

    def matches(self, at: Reading) -> Matches:
        if not self.can_match(at.view, at.r):
            return {}
        lengths = at.view.segment.lengths[self._field]
        is_live = at.view.overlay.is_live
        return {
            doc: self._idf * norm(len(positions), lengths[doc], self._average)
            for doc, positions in at.postings(self._field, self._term).items()
            if is_live(doc)
        }


class _PhraseNode(Node):
    def __init__(self, stats: Stats, field: str, terms: Sequence[tuple[str, int]], slop: int) -> None:
        self._field = field
        self._terms = terms
        self._slop = slop
        self._possible = all(stats.frequency(field, term) for term, _ in terms)
        self._idf = sum(stats.idf(field, term) for term, _ in terms)
        self._average = stats.field(field)[1]

    def candidates(self, view: View) -> Iterable[int]:
        infos = [view.segment.info(self._field, term) for term, _ in self._terms]
        found = [info.ranges for info in infos if info is not None]
        if not found or len(found) < len(infos):
            return ()
        shortest = min(found, key=len)
        return shortest

    def can_match(self, view: View, r: int) -> bool:
        for term, _ in self._terms:
            info = view.segment.info(self._field, term)
            if info is None or r not in info.pairs:
                return False
        return bool(self._terms) and view.has_live(r)

    def ceiling(self, view: View, r: int) -> float:
        return self._idf * (K1 + 1) if self._possible else 0.0

    def matches(self, at: Reading) -> Matches:
        if not self.can_match(at.view, at.r):
            return {}
        blocks = {term: at.postings(self._field, term) for term, _ in self._terms}
        lengths = at.view.segment.lengths[self._field]
        found = {}
        for doc in min(blocks.values(), key=len):
            if not at.view.overlay.is_live(doc) or not all(doc in block for block in blocks.values()):
                continue
            positions = [blocks[term][doc] for term, _ in self._terms]
            frequency = phrase_frequency(self._terms, positions, self._slop)
            if frequency:
                found[doc] = self._idf * norm(frequency, lengths[doc], self._average)
        return found


class _RangeNode(Node):
    def __init__(self, query: Range) -> None:
        self._field = query.field
        self._low = query.low
        self._high = query.high

    def _within(self, number: int | None) -> bool:
        return (
            number is not None
            and (self._low is None or self._low <= number)
            and (self._high is None or number <= self._high)
        )

    def _docs(self, view: View, r: int) -> Iterator[int]:
        for doc in view.docs(r):
            if self._within(view.overlay.number(view.segment, self._field, doc)):
                yield doc

    def candidates(self, view: View) -> Iterable[int]:
        return view.ranges

    def can_match(self, view: View, r: int) -> bool:
        return next(self._docs(view, r), None) is not None

    def ceiling(self, view: View, r: int) -> float:
        return 0.0

    def matches(self, at: Reading) -> Matches:
        return dict.fromkeys(self._docs(at.view, at.r), 0.0)

    # Over a whole segment the matches are a slice of its order by the field, and what was renumbered.

    def _slice(self, view: View) -> tuple[int, int]:
        """Where the numbers of the segment within the limits lie in its ascending order."""
        values = view.segment.orders[self._field].values
        start = 0 if self._low is None else bisect_left(values, self._low)
        end = len(values) if self._high is None else bisect_right(values, self._high)
        return start, max(start, end)

    def found(self, view: View) -> list[int]:
        start, end = self._slice(view)
        changed = view.changed(self._field)
        order = view.segment.orders[self._field].ascending
        docs = [doc for doc in order[start:end] if doc not in changed]
        docs += [doc for doc, number in changed.items() if self._within(number)]
        return [doc for doc in docs if view.overlay.is_live(doc)]

    def size(self, view: View) -> int | None:
        start, end = self._slice(view)
        return end - start + len(view.changed(self._field))

    def weigh(self, view: View, doc: int, evaluate: Evaluate) -> float | None:
        return 0.0 if self._within(view.overlay.number(view.segment, self._field, doc)) else None

    def first(
        self, views: Sequence[View], key: SortKey, start: Rank | None, limit: int, evaluate: Evaluate
    ) -> list[Found]:
        ranked = ((key.of(view, doc), view.number, doc) for view in views for doc in self.found(view))
        behind = (item for item in ranked if start is None or item[0] > start)
        return [(number, doc, 0.0) for _, number, doc in heapq.nsmallest(limit, behind)]


class _BoolNode(Node):
    def __init__(
        self, must: list[Node], should: list[Node], must_not: list[Node], filters: list[Node]
    ) -> None:
        self._must = must
        self._should = should
        self._must_not = must_not
        self._required = [*must, *filters]

    def candidates(self, view: View) -> Iterable[int]:
        if self._required:
            found: list[list[int]] = [list(node.candidates(view)) for node in self._required]
            shortest = min(found, key=len)
            return shortest
        if self._should:
            return set().union(*(node.candidates(view) for node in self._should))
        return view.ranges

    def can_match(self, view: View, r: int) -> bool:
        if self._required:
            return all(node.can_match(view, r) for node in self._must or self._required)
        if self._should:
            return any(node.can_match(view, r) for node in self._should)
        return view.has_live(r)

    def ceiling(self, view: View, r: int) -> float:
        total = 0.0
        for node in self._must:
            total += node.ceiling(view, r)
        for node in self._should:
            if node.can_match(view, r):
                total += node.ceiling(view, r)
        return total

    def matches(self, at: Reading) -> Matches:
        if not self.can_match(at.view, at.r):
            return {}
        # Stop as soon as nothing is left: further clauses would decode blocks for nothing.
        docs: set[int] | None = None
        must = []
        for number, node in enumerate(self._required):
            matches = node.matches(at)
            if number < len(self._must):
                must.append(matches)
            docs = set(matches) if docs is None else docs.intersection(matches)
            if not docs:
                return {}
        should = [node.matches(at) for node in self._should]
        if docs is None:
            docs = set().union(*should) if self._should else set(at.view.docs(at.r))
        for node in self._must_not:
            if not docs:
                return {}
            docs.difference_update(node.matches(at))
        found = {}
        for doc in sorted(docs):
            weight = 0.0
            for matches in must:
                weight += matches[doc]
            for matches in should:
                weight += matches.get(doc, 0.0)
            found[doc] = weight
        return found


def _negated(rank: Rank) -> tuple[int, int, int]:
    return -rank[0], -rank[1], -rank[2]


def prepare(analyzer: Analyzer, stats: Stats, query: Query) -> Node:
    """``query`` has to be checked."""
    if isinstance(query, Term):
        return _TermNode(stats, query.field, query.text)
    if isinstance(query, Phrase):
        return _PhraseNode(stats, query.field, analyzer.phrase_terms(query.field, query.text), query.slop)
    if isinstance(query, Range):
        return _RangeNode(query)
    return _BoolNode(
        [prepare(analyzer, stats, clause) for clause in query.must],
        [prepare(analyzer, stats, clause) for clause in query.should],
        [prepare(analyzer, stats, clause) for clause in query.must_not],
        [prepare(analyzer, stats, clause) for clause in query.filter],
    )
