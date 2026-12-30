"""The order by a number: that of each segment as it was made, corrected for what changed since."""

from __future__ import annotations

import heapq
from bisect import bisect_right
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from .view import View

Rank = tuple[bool, int, int]
"""Whether the number is missing, the number times the sign of the direction, the insertion order."""

Ranked = tuple[Rank, int, int]
"""Rank, number of the view and document."""


@dataclass(frozen=True)
class SortKey:
    field: str
    sign: int  # 1 ascending, -1 descending

    def rank(self, value: int | None, seq: int) -> Rank:
        return (True, 0, seq) if value is None else (False, self.sign * value, seq)

    def number(self, view: View, doc: int) -> int | None:
        return view.overlay.number(view.segment, self.field, doc)

    def of(self, view: View, doc: int) -> Rank:
        return self.rank(self.number(view, doc), view.segment.seqs[doc])

    def walk(self, view: View, cursor: Rank | None) -> Iterable[Ranked]:
        """The live documents behind ``cursor`` in the order of the ranking. Taking the next one costs no
        more than the deleted and renumbered documents that are passed; starting costs what was renumbered."""
        changed = view.changed(self.field)
        seqs = view.segment.seqs
        moved: list[Ranked] = sorted(
            (self.rank(value, seqs[doc]), view.number, doc)
            for doc, value in changed.items()
            if view.overlay.is_live(doc)
        )
        if cursor is not None:
            moved = moved[bisect_right(moved, cursor, key=lambda item: item[0]) :]
        return heapq.merge(self._unchanged(view, cursor, changed), moved)

    def _unchanged(self, view: View, cursor: Rank | None, changed: dict[int, int | None]) -> Iterator[Ranked]:
        order = view.segment.orders[self.field]
        column = view.segment.numbers[self.field]
        seqs = view.segment.seqs
        for docs in (order.ascending if self.sign > 0 else order.descending, order.missing):
            start = 0
            if cursor is not None:
                start = bisect_right(docs, cursor, key=lambda doc: self.rank(column[doc], seqs[doc]))
            for index in range(start, len(docs)):
                doc = docs[index]
                if view.overlay.is_live(doc) and (doc not in changed or changed[doc] is None):
                    yield self.rank(column[doc], seqs[doc]), view.number, doc
