"""Counting the values of a keyword field over matching documents, by ordinal."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

from .segment import Segment


def count_values(field: str, matches: Iterable[tuple[Segment, Iterable[int]]]) -> dict[str, int]:
    totals: Counter[str] = Counter()
    for segment, docs in matches:
        column = segment.keywords.get(field)
        if column is None:
            continue
        ordinals: Counter[int] = Counter()
        for doc in docs:
            ordinals.update(column.ords[doc])
        for ordinal, count in ordinals.items():
            totals[column.values[ordinal]] += count
    return dict(totals)
