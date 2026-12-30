"""One segment as a searcher sees it, and one of its ranges while a call evaluates it."""

from __future__ import annotations

from collections.abc import Iterator

from .blocks import RANGE
from .merge import Part


class View:
    """``number`` tells the segments of a searcher apart."""

    def __init__(self, number: int, part: Part) -> None:
        self.number = number
        self.segment, self.overlay = part
        self._changed: dict[str, dict[int, int | None]] = {}

    def changed(self, field: str) -> dict[int, int | None]:
        """`Overlay.changed`, made once."""
        found = self._changed.get(field)
        if found is None:
            found = self._changed[field] = self.overlay.changed(field)
        return found

    @property
    def ranges(self) -> range:
        return range((len(self.segment) + RANGE - 1) // RANGE)

    def has_live(self, r: int) -> bool:
        size = min(RANGE, len(self.segment) - RANGE * r)
        return bool(self.overlay.dead.get(r, 0) != (1 << size) - 1)

    def docs(self, r: int) -> Iterator[int]:
        """The live documents of a range."""
        dead = self.overlay.dead.get(r, 0)
        for doc in range(RANGE * r, min(RANGE * (r + 1), len(self.segment))):
            if not dead >> doc % RANGE & 1:
                yield doc


class Reading:
    """A call evaluates each range once, with one of these, and so decodes every block at most once."""

    def __init__(self, view: View, r: int) -> None:
        self.view = view
        self.r = r
        self._decoded: dict[tuple[str, str], dict[int, list[int]]] = {}

    def postings(self, field: str, term: str) -> dict[int, list[int]]:
        """Only for a term that has a block in the range."""
        found = self._decoded.get((field, term))
        if found is None:
            info = self.view.segment.info(field, term)
            assert info is not None
            found = self._decoded[field, term] = info.blocks.decode(self.r)
        return found
