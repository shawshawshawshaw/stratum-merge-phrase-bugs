"""Queries: checking them against the schema and evaluating them one range of a segment at a time."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from .analysis import Analyzer
from .api import K1, Bool, Keyword, Number, Phrase, Query, QueryError, Range, Sort, Term, Text
from .bm25 import norm
from .phrase import phrase_frequency
from .stats import Stats
from .view import BlockCache, View

Matches = dict[int, float]
"""Document number to weight."""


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


class Node(ABC):
    """A checked query, prepared for the statistics of one searcher."""

    def __init__(self) -> None:
        self._ranges: dict[int, frozenset[int]] = {}

    def ranges(self, view: View) -> frozenset[int]:
        """The ranges of a segment in which the query can match. This decodes nothing."""
        found = self._ranges.get(view.number)
        if found is None:
            found = self._ranges[view.number] = self._find_ranges(view)
        return found

    @abstractmethod
    def _find_ranges(self, view: View) -> frozenset[int]: ...

    @abstractmethod
    def ceiling(self, view: View, r: int) -> float:
        """No document of the range weighs more; only for a range in which the query can match."""

    @abstractmethod
    def matches(self, view: View, r: int, cache: BlockCache) -> Matches:
        """The live documents of the range that match."""


class _TermNode(Node):
    def __init__(self, stats: Stats, field: str, term: str) -> None:
        super().__init__()
        self._field = field
        self._term = term
        self._frequency = stats.frequency(field, term)
        self._idf = stats.idf(field, term)
        self._average = stats.field(field)[1]

    def _find_ranges(self, view: View) -> frozenset[int]:
        info = view.segment.info(self._field, self._term)
        return frozenset() if info is None else view.live_ranges.intersection(info.pairs)

    def ceiling(self, view: View, r: int) -> float:
        info = view.segment.info(self._field, self._term)
        assert info is not None
        if not self._frequency:
            return 0.0  # only deleted documents have the term
        return self._idf * max(norm(f, length, self._average) for f, length in info.pairs[r])

    def matches(self, view: View, r: int, cache: BlockCache) -> Matches:
        if r not in self.ranges(view):
            return {}
        lengths = view.segment.lengths[self._field]
        return {
            doc: self._idf * norm(len(positions), lengths[doc], self._average)
            for doc, positions in cache.postings(view, self._field, self._term, r).items()
            if view.overlay.is_live(doc)
        }


class _PhraseNode(Node):
    def __init__(self, stats: Stats, field: str, terms: Sequence[tuple[str, int]], slop: int) -> None:
        super().__init__()
        self._field = field
        self._terms = terms
        self._slop = slop
        self._possible = all(stats.frequency(field, term) for term, _ in terms)
        self._idf = sum(stats.idf(field, term) for term, _ in terms)
        self._average = stats.field(field)[1]

    def _find_ranges(self, view: View) -> frozenset[int]:
        if not self._terms:
            return frozenset()
        found = view.live_ranges
        for term, _ in self._terms:
            info = view.segment.info(self._field, term)
            if info is None:
                return frozenset()
            found = found.intersection(info.pairs)
        return found

    def ceiling(self, view: View, r: int) -> float:
        return self._idf * (K1 + 1) if self._possible else 0.0

    def matches(self, view: View, r: int, cache: BlockCache) -> Matches:
        if r not in self.ranges(view):
            return {}
        blocks = {term: cache.postings(view, self._field, term, r) for term, _ in self._terms}
        lengths = view.segment.lengths[self._field]
        found = {}
        for doc in min(blocks.values(), key=len):
            if not view.overlay.is_live(doc) or not all(doc in block for block in blocks.values()):
                continue
            positions = [blocks[term][doc] for term, _ in self._terms]
            frequency = phrase_frequency(self._terms, positions, self._slop)
            if frequency:
                found[doc] = self._idf * norm(frequency, lengths[doc], self._average)
        return found


class _RangeNode(Node):
    def __init__(self, query: Range) -> None:
        super().__init__()
        self._query = query

    def _docs(self, view: View, r: int) -> Matches:
        low, high = self._query.low, self._query.high
        found = {}
        for doc in view.docs(r):
            number = view.overlay.number(view.segment, self._query.field, doc)
            if number is not None and (low is None or low <= number) and (high is None or number <= high):
                found[doc] = 0.0
        return found

    def _find_ranges(self, view: View) -> frozenset[int]:
        return frozenset(r for r in view.live_ranges if self._docs(view, r))

    def ceiling(self, view: View, r: int) -> float:
        return 0.0

    def matches(self, view: View, r: int, cache: BlockCache) -> Matches:
        return self._docs(view, r)


class _BoolNode(Node):
    def __init__(
        self, must: list[Node], should: list[Node], must_not: list[Node], filters: list[Node]
    ) -> None:
        super().__init__()
        self._must = must
        self._should = should
        self._must_not = must_not
        self._filters = filters

    def _find_ranges(self, view: View) -> frozenset[int]:
        required = [*self._must, *self._filters]
        if required:
            found = view.live_ranges
            for node in required:
                found = found.intersection(node.ranges(view))
            return found
        if self._should:
            return frozenset().union(*(node.ranges(view) for node in self._should))
        return view.live_ranges

    def ceiling(self, view: View, r: int) -> float:
        total = 0.0
        for node in self._must:
            total += node.ceiling(view, r)
        for node in self._should:
            if r in node.ranges(view):
                total += node.ceiling(view, r)
        return total

    def matches(self, view: View, r: int, cache: BlockCache) -> Matches:
        if r not in self.ranges(view):
            return {}
        # Stop as soon as nothing is left: further clauses would decode blocks for nothing.
        docs: set[int] | None = None
        must = []
        for number, node in enumerate([*self._must, *self._filters]):
            matches = node.matches(view, r, cache)
            if number < len(self._must):
                must.append(matches)
            docs = set(matches) if docs is None else docs.intersection(matches)
            if not docs:
                return {}
        should = [node.matches(view, r, cache) for node in self._should]
        if docs is None:
            docs = set().union(*should) if self._should else set(view.docs(r))
        for node in self._must_not:
            if not docs:
                return {}
            docs.difference_update(node.matches(view, r, cache))
        found = {}
        for doc in sorted(docs):
            weight = 0.0
            for matches in must:
                weight += matches[doc]
            for matches in should:
                weight += matches.get(doc, 0.0)
            found[doc] = weight
        return found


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
