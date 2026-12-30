"""What a segment keeps per term: the postings in blocks, and per block what bounds its scores."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from .blocks import RANGE, BlockList
from .codec import Reader, Writer

Pairs = tuple[tuple[int, int], ...]
"""Pairs of a frequency and a field length."""


def undominated(pairs: Iterable[tuple[int, int]]) -> Pairs:
    """The pairs that no other one beats with a frequency at least as high and a length at most as long."""
    kept: list[tuple[int, int]] = []
    for frequency, length in sorted(pairs, key=lambda pair: (-pair[0], pair[1])):
        if not kept or length < kept[-1][1]:
            kept.append((frequency, length))
    return ((kept[0][0], kept[-1][1]),) if kept else ()


@dataclass(frozen=True)
class TermPostings:
    """``doc_count`` counts stored documents; ``pairs`` has an entry for every range with a block."""

    doc_count: int
    blocks: BlockList
    pairs: dict[int, Pairs]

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
        for r in self.blocks.ranges:
            out.uint(len(self.pairs[r]))
            for frequency, length in self.pairs[r]:
                out.uint(frequency)
                out.uint(length)

    @classmethod
    def read(cls, source: Reader) -> TermPostings:
        doc_count = source.uint()
        blocks = BlockList.from_bytes(source.blob())
        pairs = {
            r: tuple((source.uint(), source.uint()) for _ in range(source.uint())) for r in blocks.ranges
        }
        return cls(doc_count, blocks, pairs)
