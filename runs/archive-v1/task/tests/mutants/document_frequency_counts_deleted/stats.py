"""Statistics over the live documents of a set of segments, computed when first needed."""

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
            for segment, overlay in self._parts:
                if name not in segment.lengths:
                    continue
                column = segment.lengths[name]
                count += segment.length_counts[name]
                total += segment.length_totals[name]
                for doc in overlay.dead:
                    total -= column[doc]
                    count -= 1 if column[doc] else 0
            found = self._fields[name] = (count, total / count if count else 1.0)
        return found

    def frequency(self, field: str, term: str) -> int:
        """The number of documents that have the term."""
        found = self._frequencies.get((field, term))
        if found is None:
            found = 0
            for segment, overlay in self._parts:
                info = segment.info(field, term)
                if info is None:
                    continue
                if overlay.dead and overlay.live(segment) == 0:
                    postings = segment.postings(field, term)
                    assert postings is not None
                    found += sum(1 for doc in postings if overlay.is_live(doc))
                else:
                    found += info.doc_count
            self._frequencies[field, term] = found
        return found

    def idf(self, field: str, term: str) -> float:
        return idf(self.field(field)[0], self.frequency(field, term))
