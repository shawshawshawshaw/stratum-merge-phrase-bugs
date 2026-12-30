"""A picture of the state of an index: segments with frozen overlays."""

from __future__ import annotations

import heapq
from collections.abc import Iterator, Sequence

from .analysis import Analyzer
from .api import Bool, Hit, Keyword, Query, QueryError, Sort
from .blocks import RANGE
from .facets import count_values
from .merge import Part
from .query import Found, Matches, Node, Spot, check_query, check_sort, prepare
from .sorting import SortKey
from .stats import Stats
from .view import Reading, View


class Searcher:
    """Nothing changes a searcher after it was opened."""

    def __init__(self, analyzer: Analyzer, parts: Sequence[Part]) -> None:
        self._analyzer = analyzer
        self._views = tuple(View(number, part) for number, part in enumerate(parts))
        self._stats = Stats(tuple(parts))

    def search(
        self, query: Query, limit: int = 10, sort: Sort | None = None, after: Hit | None = None
    ) -> list[Hit]:
        node = self._prepare(query)
        if sort is not None:
            check_sort(self._analyzer, sort)
        if limit < 1:
            raise QueryError("limit must be at least 1")
        seq = 0
        if after is not None:
            found = self._locate(after.key)
            if found is None:
                raise QueryError("`after` is not a hit of this searcher")
            seq = found[0].segment.seqs[found[1]]
        if sort is None:
            return self._by_score(node, limit, None if after is None else (-after.score, seq))
        return self._by_number(node, limit, sort, None if after is None else (after.value, seq))

    def _by_score(self, node: Node, limit: int, cursor: tuple[float, int] | None) -> list[Hit]:
        """Visit the spots with the highest ceilings first, until none can change the result."""
        queue: list[tuple[float, int, int, int, Spot]] = []  # -ceiling, first seq, segment, range, spot

        def offer(view: View, spot: Spot) -> None:
            bound, r = node.bound(view, spot)
            # Rounding is monotonic; the slack covers the last bits of the float arithmetic.
            ceiling = round(bound * (1 + 1e-12) + 1e-12, 6)
            heapq.heappush(queue, (-ceiling, view.segment.seqs[RANGE * r], view.number, r, spot))

        for view in self._views:
            for spot in node.tops(view):
                offer(view, spot)
        best: list[tuple[float, int, str]] = []  # a heap of (score, -seq, key), worst first
        while queue:
            negated_ceiling, first_seq, number, r, spot = heapq.heappop(queue)
            if len(best) == limit:
                score, negated_seq, _ = best[0]
                if -negated_ceiling < score:
                    break
                if -negated_ceiling == score and first_seq > -negated_seq:
                    continue  # could only tie with the worst hit, and would come behind it
            view = self._views[number]
            if spot[0]:
                for child in node.below(view, spot):
                    offer(view, child)
                continue
            for doc, weight in node.matches(Reading(view, r)).items():
                score, seq = round(weight, 6), view.segment.seqs[doc]
                if cursor is not None and (-score, seq) <= cursor:
                    continue
                if len(best) < limit:
                    heapq.heappush(best, (score, -seq, view.segment.keys[doc]))
                elif (score, -seq) > best[0][:2]:
                    heapq.heapreplace(best, (score, -seq, view.segment.keys[doc]))
        return [Hit(key, score) for score, _, key in sorted(best, reverse=True)]

    def _by_number(
        self, node: Node, limit: int, sort: Sort, cursor: tuple[int | None, int] | None
    ) -> list[Hit]:
        """Go through the documents in the order of the ranking and evaluate the ranges that come up. If
        that has passed as many documents as the query can match, have the query list its matches instead,
        so that the work follows the smaller of the two."""
        field, direction = sort
        key = SortKey(field, 1 if direction == "asc" else -1)
        start = None if cursor is None else key.rank(*cursor)
        evaluated: dict[tuple[int, int], Matches] = {}

        def evaluate(view: View, r: int) -> Matches:
            matches = evaluated.get((view.number, r))
            if matches is None:
                matches = evaluated[view.number, r] = node.matches(Reading(view, r))
            return matches

        sizes = [node.size(view) for view in self._views]
        budget = None if None in sizes else sum(filter(None, sizes))
        found: list[Found] = []
        walk = heapq.merge(*(key.walk(view, start) for view in self._views))
        for passed, (_, number, doc) in enumerate(walk):
            if passed == budget and passed < 0:
                found = node.first(self._views, key, start, limit, evaluate)
                break
            weight = node.weigh(self._views[number], doc, evaluate)
            if weight is not None:
                found.append((number, doc, weight))
                if len(found) == limit:
                    break
        return [
            Hit(view.segment.keys[doc], round(weight, 6), key.number(view, doc))
            for view, doc, weight in ((self._views[number], doc, weight) for number, doc, weight in found)
        ]

    def count(self, query: Query) -> int:
        return sum(1 for _, docs in self._scan(self._prepare(query)) for _ in docs)

    def get(self, key: str) -> dict[str, str | int | list[str]] | None:
        found = self._locate(key)
        if found is None:
            return None
        view, doc = found
        segment = view.segment
        document: dict[str, str | int | list[str]] = {}
        for name in self._analyzer.fields:
            if name in self._analyzer.numbers:
                number = view.overlay.number(segment, name, doc)
                if number is not None:
                    document[name] = number
            elif name in segment.stored and segment.stored[name][doc]:
                document[name] = list(segment.stored[name][doc])
        return document

    def facet(self, field: str, query: Query = Bool()) -> dict[str, int]:  # noqa: B008
        if not isinstance(self._analyzer.fields.get(field), Keyword):
            raise QueryError(f"not a keyword field: {field!r}")
        node = self._prepare(query)
        return count_values(field, ((view.segment, docs) for view, docs in self._scan(node)))

    def matching_keys(self, query: Query) -> Iterator[str]:
        for view, docs in self._scan(self._prepare(query)):
            for doc in docs:
                yield view.segment.keys[doc]

    def _prepare(self, query: Query) -> Node:
        check_query(self._analyzer, query)
        return prepare(self._analyzer, self._stats, query)

    def _scan(self, node: Node) -> Iterator[tuple[View, list[int]]]:
        """All matching documents, per segment."""
        for view in self._views:
            yield view, node.found(view)

    def _locate(self, key: str) -> tuple[View, int] | None:
        for view in self._views:
            doc = view.segment.doc_of.get(key)
            if doc is not None and view.overlay.is_live(doc):
                return view, doc
        return None
