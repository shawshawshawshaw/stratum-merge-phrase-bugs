"""A picture of the state of an index: segments with frozen overlays."""

from __future__ import annotations

import heapq
from collections.abc import Iterator, Sequence

from .analysis import Analyzer
from .api import Bool, Hit, Keyword, Query, QueryError, Sort
from .facets import count_values
from .merge import Part
from .query import Evaluator, check_query, check_sort
from .stats import Stats


class Searcher:
    """Nothing changes a searcher after it was opened."""

    def __init__(self, analyzer: Analyzer, parts: Sequence[Part]) -> None:
        self._analyzer = analyzer
        self._parts = tuple(parts)
        self._evaluator = Evaluator(analyzer, Stats(self._parts))

    def search(
        self, query: Query, limit: int = 10, sort: Sort | None = None, after: Hit | None = None
    ) -> list[Hit]:
        check_query(self._analyzer, query)
        if sort is not None:
            check_sort(self._analyzer, sort)
        if limit < 1:
            raise QueryError("limit must be at least 1")
        seq = 0
        if after is not None:
            found = self._locate(after.key)
            if found is None:
                raise QueryError("`after` is not a hit of this searcher")
            seq = found[0][0].seqs[found[1]]
        if sort is None:
            return self._by_score(query, limit, None if after is None else (-after.score, seq))
        return self._by_number(query, limit, sort, None if after is None else (after.value, seq))

    def _by_score(self, query: Query, limit: int, cursor: tuple[float, int] | None) -> list[Hit]:
        bounded = []
        for number, (segment, overlay) in enumerate(self._parts):
            bound = self._evaluator.bound(segment, query) if overlay.live(segment) else None
            if bound is not None:
                # Rounding is monotonic; the slack covers the last bits of the float arithmetic.
                bounded.append((round(bound * (1 + 1e-12) + 1e-12, 6), number))
        bounded.sort(key=lambda item: (-item[0], item[1]))
        best: list[tuple[float, int, str]] = []  # a heap of (score, -seq, key), worst first
        for ceiling, number in bounded:
            segment = self._parts[number][0]
            if len(best) == limit:
                score, negated, _ = best[0]
                if ceiling < score or (ceiling == score and segment.min_seq > -negated):
                    continue  # no document here can displace the worst one
            for doc, weight in self._evaluator.matches(self._parts[number], query).items():
                score, seq = round(weight, 6), segment.seqs[doc]
                if cursor is not None and (-score, seq) <= cursor:
                    continue
                if len(best) < limit:
                    heapq.heappush(best, (score, -seq, segment.keys[doc]))
                elif (score, -seq) > best[0][:2]:
                    heapq.heapreplace(best, (score, -seq, segment.keys[doc]))
        return [Hit(key, score) for score, _, key in sorted(best, reverse=True)]

    def _by_number(
        self, query: Query, limit: int, sort: Sort, cursor: tuple[int | None, int] | None
    ) -> list[Hit]:
        field, direction = sort
        sign = 1 if direction == "asc" else -1

        def order(value: int | None, seq: int) -> tuple[bool, int, int]:
            return (True, 0, seq) if value is None else (False, sign * value, sign * seq)

        start = None if cursor is None else order(*cursor)
        ranked = []
        for segment, overlay in self._parts:
            for doc, weight in self._evaluator.matches((segment, overlay), query).items():
                value = overlay.number(segment, field, doc)
                rank = order(value, segment.seqs[doc])
                if start is None or rank > start:
                    ranked.append((rank, Hit(segment.keys[doc], round(weight, 6), value)))
        return [hit for _, hit in heapq.nsmallest(limit, ranked, key=lambda item: item[0])]

    def count(self, query: Query) -> int:
        check_query(self._analyzer, query)
        return sum(len(self._evaluator.matches(part, query)) for part in self._parts)

    def get(self, key: str) -> dict[str, str | int | list[str]] | None:
        found = self._locate(key)
        if found is None:
            return None
        (segment, overlay), doc = found
        document: dict[str, str | int | list[str]] = {}
        for name in self._analyzer.fields:
            if name in self._analyzer.numbers:
                number = overlay.number(segment, name, doc)
                if number is not None:
                    document[name] = number
            elif name in segment.stored and segment.stored[name][doc]:
                document[name] = list(segment.stored[name][doc])
        return document

    def facet(self, field: str, query: Query = Bool()) -> dict[str, int]:  # noqa: B008
        if not isinstance(self._analyzer.fields.get(field), Keyword):
            raise QueryError(f"not a keyword field: {field!r}")
        check_query(self._analyzer, query)
        return count_values(field, ((p[0], self._evaluator.matches(p, query)) for p in self._parts))

    def matching_keys(self, query: Query) -> Iterator[str]:
        check_query(self._analyzer, query)
        for segment, overlay in self._parts:
            for doc in self._evaluator.matches((segment, overlay), query):
                yield segment.keys[doc]

    def _locate(self, key: str) -> tuple[Part, int] | None:
        for segment, overlay in self._parts:
            doc = segment.doc_of.get(key)
            if doc is not None and overlay.is_live(doc):
                return (segment, overlay), doc
        return None
