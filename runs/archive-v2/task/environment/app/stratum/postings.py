"""What a segment keeps per term: the postings in blocks, and what bounds their scores."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .blocks import BlockList
from .codec import Reader, Writer

Postings = dict[int, list[int]]
"""Document number to positions, in ascending order of both."""


@dataclass(frozen=True)
class TermPostings:
    """One dictionary entry. ``max_tf`` and ``min_length`` bound the score of every document of the list."""

    doc_count: int
    max_tf: int
    min_length: int
    blocks: BlockList

    @classmethod
    def build(cls, postings: Mapping[int, Sequence[int]], lengths: Sequence[int]) -> TermPostings:
        """``postings``: document to positions; ``lengths``: the length of the field in every document."""
        return cls(
            len(postings),
            max(len(positions) for positions in postings.values()),
            min(lengths[doc] for doc in postings),
            BlockList.build(postings),
        )

    def decode(self) -> Postings:
        postings: Postings = {}
        for r in self.blocks.ranges:
            postings.update(self.blocks.decode(r))
        return postings

    def write(self, out: Writer) -> None:
        out.uint(self.doc_count)
        out.uint(self.max_tf)
        out.uint(self.min_length)
        out.blob(self.blocks.to_bytes())

    @classmethod
    def read(cls, source: Reader) -> TermPostings:
        return cls(source.uint(), source.uint(), source.uint(), BlockList.from_bytes(source.blob()))
