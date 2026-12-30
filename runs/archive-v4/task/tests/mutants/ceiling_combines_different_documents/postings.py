"""What a segment keeps per term: the postings in blocks, and what bounds the scores of blocks."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import chain

from .blocks import RANGE, BlockList
from .codec import Reader, Writer

FAN = 8
"""How many blocks, or groups of blocks, make a group."""

Pairs = tuple[tuple[int, ...], tuple[int, ...]]
"""Frequencies and, at the same places, field lengths."""


def undominated(pairs: Iterable[tuple[int, int]]) -> Pairs:
    """The pairs that no other one beats with a frequency at least as high and a length at most as long."""
    frequencies: list[int] = []
    lengths: list[int] = []
    for frequency, length in sorted(pairs, key=lambda pair: (-pair[0], pair[1])):
        if not lengths or length < lengths[-1]:
            frequencies.append(frequency)
            lengths.append(length)
    return tuple(frequencies[:1]), tuple(lengths[-1:])


@dataclass(frozen=True)
class TermPostings:
    """``doc_count`` counts stored documents; ``pairs`` has an entry for every range with a block.

    ``ranges`` are these ranges in order. ``levels`` is a tree over them for finding the best ones: level 0
    has the pairs of each block, every further level those of each `FAN` entries of the level below.
    """

    doc_count: int
    blocks: BlockList
    pairs: dict[int, Pairs]
    ranges: list[int] = field(init=False)
    levels: list[list[Pairs]] = field(init=False)

    def __post_init__(self) -> None:
        ranges = self.blocks.ranges
        level = [self.pairs[r] for r in ranges]
        levels = [level]
        while len(level) > FAN:
            level = [
                undominated(chain.from_iterable(zip(*pairs, strict=True) for pairs in level[i : i + FAN]))
                for i in range(0, len(level), FAN)
            ]
            levels.append(level)
        object.__setattr__(self, "ranges", ranges)
        object.__setattr__(self, "levels", levels)

    @classmethod
    def build(cls, postings: Mapping[int, Sequence[int]], lengths: Sequence[int]) -> TermPostings:
        """``postings``: document to positions; ``lengths``: the length of the field in every document."""
        occurring: dict[int, list[tuple[int, int]]] = {}
        for doc in sorted(postings):
            occurring.setdefault(doc // RANGE, []).append((len(postings[doc]), lengths[doc]))
        pairs = {r: undominated(found) for r, found in occurring.items()}
        return cls(len(postings), BlockList.build(postings), pairs)

    def write(self, out: Writer) -> None:
        out.uint(self.doc_count)
        out.blob(self.blocks.to_bytes())
        for r in self.ranges:
            frequencies, lengths = self.pairs[r]
            out.uint(len(frequencies))
            for frequency, length in zip(frequencies, lengths, strict=True):
                out.uint(frequency)
                out.uint(length)

    @classmethod
    def read(cls, source: Reader) -> TermPostings:
        doc_count = source.uint()
        blocks = BlockList.from_bytes(source.blob())
        pairs = {
            r: undominated([(source.uint(), source.uint()) for _ in range(source.uint())])
            for r in blocks.ranges
        }
        return cls(doc_count, blocks, pairs)
