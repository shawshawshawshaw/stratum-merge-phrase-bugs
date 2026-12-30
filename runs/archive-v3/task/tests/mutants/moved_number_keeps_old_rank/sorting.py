"""The order by a number: that of each segment as it was made, corrected for what changed since."""

from __future__ import annotations

import heapq
from bisect import bisect_right
from collections.abc import Iterable, Iterator

from .view import View

Rank = tuple[bool, int, int]
"""Whether the number is missing, the number times the sign of the direction, the insertion order."""

Ranked = tuple[Rank, int, int, int | None]
"""Rank, number of the view, document and its number."""


def rank(value: int | None, seq: int, sign: int) -> Rank:
    return (True, 0, seq) if value is None else (False, sign * value, seq)


def ranked(view: View, field: str, sign: int, cursor: Rank | None) -> Iterable[Ranked]:
    """The live documents behind ``cursor`` in the order of the ranking. Taking the next one costs no more
    than the deleted and renumbered documents that are passed; starting costs what was renumbered."""
    changed = view.overlay.changed(field)
    moved: list[Ranked] = sorted(
        (rank(value, view.segment.seqs[doc], sign), view.number, doc, value)
        for doc, value in changed.items()
        if view.overlay.is_live(doc)
    )
    if cursor is not None:
        moved = moved[bisect_right(moved, cursor, key=lambda item: item[0]) :]
    return heapq.merge(_unchanged(view, field, sign, cursor, changed), moved)


def _unchanged(
    view: View, field: str, sign: int, cursor: Rank | None, changed: dict[int, int | None]
) -> Iterator[Ranked]:
    order = view.segment.orders[field]
    column = view.segment.numbers[field]
    seqs = view.segment.seqs
    for docs in (order.ascending if sign > 0 else order.descending, order.missing):
        start = 0
        if cursor is not None:
            start = bisect_right(docs, cursor, key=lambda doc: rank(column[doc], seqs[doc], sign))
        for index in range(start, len(docs)):
            doc = docs[index]
            if view.overlay.is_live(doc) and (doc not in changed or changed[doc] is None):
                yield rank(column[doc], seqs[doc], sign), view.number, doc, column[doc]
