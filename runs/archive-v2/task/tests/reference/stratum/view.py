"""One segment as a searcher sees it, and the blocks that one call has decoded."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from functools import cached_property

from .blocks import RANGE
from .merge import Part


class View:
    """``number`` tells the segments of a searcher apart."""

    def __init__(self, number: int, part: Part) -> None:
        self.number = number
        self.segment, self.overlay = part

    @cached_property
    def live_ranges(self) -> frozenset[int]:
        """The ranges with a live document."""
        size = len(self.segment)
        dead = Counter(doc // RANGE for doc in self.overlay.dead)
        return frozenset(
            r for r in range((size + RANGE - 1) // RANGE) if dead[r] < min(RANGE, size - RANGE * r)
        )

    def docs(self, r: int) -> Iterator[int]:
        """The live documents of a range."""
        for doc in range(RANGE * r, min(RANGE * (r + 1), len(self.segment))):
            if self.overlay.is_live(doc):
                yield doc


class BlockCache:
    """Lives as long as one call, so that the call decodes every block at most once."""

    def __init__(self) -> None:
        self._decoded: dict[tuple[int, str, str, int], dict[int, list[int]]] = {}

    def postings(self, view: View, field: str, term: str, r: int) -> dict[int, list[int]]:
        """Only for a term that has a block in the range."""
        key = (view.number, field, term, r)
        found = self._decoded.get(key)
        if found is None:
            info = view.segment.info(field, term)
            assert info is not None
            found = self._decoded[key] = info.blocks.decode(r)
        return found
