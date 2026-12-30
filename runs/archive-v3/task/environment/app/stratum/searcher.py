"""A picture of the state of an index: segments with copies of their overlays."""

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
        place = (0, 0)
        if after is not None:
            found = self._locate(after.key)
            if found is None:
                raise QueryError("`after` is not a hit of this searcher")
            place = found
        if sort is None:
            return self._by_score(query, limit, None if after is None else (-after.score, *place))
        return self._by_number(query, limit, sort, None if after is None else (after.value, *place))

    def _by_score(self, query: Query, limit: int, cursor: tuple[float, int, int] | None) -> list[Hit]:
        bounded = []
        for number, (segment, overlay) in enumerate(self._parts):
            bound = self._evaluator.bound(segment, query) if overlay.live(segment) else None
            if bound is not None:
                bounded.append((round(bound, 6), number))
        bounded.sort(key=lambda item: (-item[0], item[1]))
        best: list[tuple[float, int, int, str]] = []  # a heap of (score, -part, -doc, key), worst first
        for ceiling, number in bounded:
            segment = self._parts[number][0]
            if len(best) == limit and ceiling <= best[0][0]:
                break  # no document here or later can displace the worst one
            for doc, weight in self._evaluator.matches(self._parts[number], query).items():
                score = round(weight, 6)
                if cursor is not None and (-score, number, doc) <= cursor:
                    continue
                entry = (score, -number, -doc, segment.keys[doc])
                if len(best) < limit:
                    heapq.heappush(best, entry)
                elif entry > best[0]:
                    heapq.heapreplace(best, entry)
        return [Hit(key, score) for score, _, _, key in sorted(best, reverse=True)]

    def _by_number(
        self, query: Query, limit: int, sort: Sort, cursor: tuple[int | None, int, int] | None
    ) -> list[Hit]:
        field, direction = sort
        sign = 1 if direction == "asc" else -1

        def order(value: int | None, number: int, doc: int) -> tuple[bool, int, int, int]:
            if value is None:
                return True, 0, number, doc
            return False, sign * value, sign * number, sign * doc

        start = None if cursor is None else order(*cursor)
        ranked = []
        for number, (segment, overlay) in enumerate(self._parts):
            for doc, weight in self._evaluator.matches((segment, overlay), query).items():
                value = overlay.number(segment, field, doc)
                rank = order(value, number, doc)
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
        number, doc = found
        segment, overlay = self._parts[number]
        document: dict[str, str | int | list[str]] = {}
        for name in self._analyzer.fields:
            if name in self._analyzer.numbers:
                value = overlay.number(segment, name, doc)
                if value is not None:
                    document[name] = value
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

    def _locate(self, key: str) -> tuple[int, int] | None:
        for number, (segment, overlay) in enumerate(self._parts):
            doc = segment.doc_of.get(key)
            if doc is not None and overlay.is_live(doc):
                return number, doc
        return None
