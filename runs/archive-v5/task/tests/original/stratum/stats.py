"""Statistics over a set of segments, computed when first needed."""

from __future__ import annotations

from collections.abc import Sequence

from .bm25 import idf
from .merge import Part


class Stats:
    def __init__(self, parts: Sequence[Part]) -> None:
        self._parts = parts
        self._fields: dict[str, tuple[int, float]] = {}
        self._frequencies: dict[tuple[str, str], int] = {}

    def field(self, name: str) -> tuple[int, float]:
        """The number of documents with a non-empty field and their average length."""
        found = self._fields.get(name)
        if found is None:
            count = total = 0
            for segment, _ in self._parts:
                if name not in segment.lengths:
                    continue
                count += segment.length_counts[name]
                total += segment.length_totals[name]
            found = self._fields[name] = (count, total / count if count else 1.0)
        return found

    def frequency(self, field: str, term: str) -> int:
        """The number of documents that have the term."""
        found = self._frequencies.get((field, term))
        if found is None:
            infos = (segment.info(field, term) for segment, _ in self._parts)
            found = sum(info.doc_count for info in infos if info is not None)
            self._frequencies[field, term] = found
        return found

    def idf(self, field: str, term: str) -> float:
        return idf(self.field(field)[0], self.frequency(field, term))
