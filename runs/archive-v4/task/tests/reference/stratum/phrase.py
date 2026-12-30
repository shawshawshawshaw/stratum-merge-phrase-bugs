"""Phrase frequency: how many smallest shifts the fitting placements of a phrase have."""

from __future__ import annotations

import heapq
from collections.abc import Sequence


def phrase_frequency(terms: Sequence[tuple[str, int]], positions: Sequence[Sequence[int]], slop: int) -> int:
    """``terms``: each phrase term with its position in the phrase, ascending; ``positions``: where the
    document has each of them, ascending and not empty. Linear in the number of positions.

    A candidate ``low`` is a smallest shift if the terms can be placed with all shifts in
    ``[low, low + slop]`` and one of them at exactly ``low``. Candidates only grow, so every term keeps a
    cursor to its first position that is not too small.
    """
    if len(terms) == 1:
        return len(positions[0])
    count = 0
    previous = None
    cursors = [0] * len(terms)
    offsets = [offset for _, offset in terms]
    shifted = [[p - offset for p in found] for found, offset in zip(positions, offsets, strict=True)]
    for low in heapq.merge(*shifted):
        if low == previous:
            continue
        previous = low
        anchors = []
        for i, found in enumerate(positions):
            cursor = cursors[i]
            while cursor < len(found) and found[cursor] < low + offsets[i]:
                cursor += 1
            if cursor == len(found):
                return count
            cursors[i] = cursor
            if found[cursor] == low + offsets[i]:
                anchors.append(i)
        if any(_fits(terms, positions, cursors, low + slop, anchor) for anchor in anchors):
            count += 1
    return count


def _fits(
    terms: Sequence[tuple[str, int]],
    positions: Sequence[Sequence[int]],
    cursors: Sequence[int],
    highest: int,
    anchor: int,
) -> bool:
    """Whether all terms can be placed while term ``anchor`` sits at its cursor.

    Equal terms need different positions. Their windows have one width and start in phrase order, so
    giving each the first free position is optimal.
    """
    taken: dict[str, int] = {}  # per term, the index of the last position given out
    for i, (term, offset) in enumerate(terms):
        if i == anchor:
            continue
        index = max(cursors[i], taken.get(term, -1) + 1)
        if term == terms[anchor][0] and index == cursors[anchor]:
            index += 1
        if index >= len(positions[i]) or positions[i][index] > highest + offset:
            return False
        taken[term] = index
    return True
