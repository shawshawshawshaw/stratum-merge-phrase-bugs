"""Phrase frequency: how many smallest shifts the fitting placements of a phrase have."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence


def phrase_frequency(terms: Sequence[tuple[str, int]], positions: Sequence[Sequence[int]], slop: int) -> int:
    """``terms``: each phrase term with its position in the phrase; ``positions``: where the document has
    each of them, ascending and not empty.
    """
    offsets = [offset for _, offset in terms]
    lows = {p - offset for found, offset in zip(positions, offsets, strict=True) for p in found}
    return sum(1 for low in lows if _fits(positions, offsets, low, low + slop))


def _fits(positions: Sequence[Sequence[int]], offsets: Sequence[int], low: int, high: int) -> bool:
    """Whether every term has a position with a shift from ``low`` to ``high``."""
    for found, offset in zip(positions, offsets, strict=True):
        index = bisect_left(found, low + offset)
        if index == len(found) or found[index] > high + offset:
            return False
    return True
