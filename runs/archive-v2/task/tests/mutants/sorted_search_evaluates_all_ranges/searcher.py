"""A picture of the state of an index: segments with frozen overlays."""

from __future__ import annotations

import heapq
from collections.abc import Iterator, Sequence

from .analysis import Analyzer
from .api import Bool, Hit, Keyword, Query, QueryError, Sort
from .blocks import RANGE
from .facets import count_values
from .merge import Part
from .query import Matches, Node, check_query, check_sort, prepare
from .stats import Stats
from .view import BlockCache, View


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
        """Visit the ranges with the highest ceilings first, until none can change the result."""
        queue = []  # (-ceiling, seq of the first document, segment, range)
        for view in self._views:
            for r in node.ranges(view):
                # Rounding is monotonic; the slack covers the last bits of the float arithmetic.
                ceiling = round(node.ceiling(view, r) * (1 + 1e-12) + 1e-12, 6)
                queue.append((-ceiling, view.segment.seqs[RANGE * r], view.number, r))
        heapq.heapify(queue)
        cache = BlockCache()
        best: list[tuple[float, int, str]] = []  # a heap of (score, -seq, key), worst first
        while queue:
            negated_ceiling, first_seq, number, r = heapq.heappop(queue)
            if len(best) == limit:
                score, negated_seq, _ = best[0]
                if -negated_ceiling < score:
                    break
                if -negated_ceiling == score and first_seq > -negated_seq:
                    continue  # could only tie with the worst hit, and would come behind it
            view = self._views[number]
            for doc, weight in node.matches(view, r, cache).items():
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
        """Go through the documents in the order of the ranking and evaluate the ranges that come up."""
        field, direction = sort
        sign = 1 if direction == "asc" else -1

        def order(value: int | None, seq: int) -> tuple[bool, int, int]:
            return (True, 0, seq) if value is None else (False, sign * value, seq)

        start = None if cursor is None else order(*cursor)
        queue = []  # (rank, segment, document, value)
        for view in self._views:
            for r in node.ranges(view):
                for doc in view.docs(r):
                    value = view.overlay.number(view.segment, field, doc)
                    rank = order(value, view.segment.seqs[doc])
                    if start is None or rank > start:
                        queue.append((rank, view.number, doc, value))
        heapq.heapify(queue)
        cache = BlockCache()
        evaluated: dict[tuple[int, int], Matches] = {
            (view.number, r): node.matches(view, r, cache) for view in self._views for r in node.ranges(view)
        }
        hits: list[Hit] = []
        while queue and len(hits) < limit:
            _, number, doc, value = heapq.heappop(queue)
            view = self._views[number]
            r = doc // RANGE
            matches = evaluated.get((number, r))
            if matches is None:
                matches = evaluated[number, r] = node.matches(view, r, cache)
            if doc in matches:
                hits.append(Hit(view.segment.keys[doc], round(matches[doc], 6), value))
        return hits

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
        cache = BlockCache()
        for view in self._views:
            yield view, [doc for r in sorted(node.ranges(view)) for doc in node.matches(view, r, cache)]

    def _locate(self, key: str) -> tuple[View, int] | None:
        for view in self._views:
            doc = view.segment.doc_of.get(key)
            if doc is not None and view.overlay.is_live(doc):
                return view, doc
        return None
