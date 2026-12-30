"""Postings in blocks, one for every range of documents, with a count of the blocks that are decoded."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from .api import StorageError

RANGE = 16
"""A block covers the documents ``RANGE * r`` to ``RANGE * r + RANGE - 1`` of its segment."""


class Meter:
    """``decoded`` counts the calls of `BlockList.decode` in this process."""

    def __init__(self) -> None:
        self.decoded = 0


meter = Meter()


class BlockList:
    """The postings of one term: which documents have it, and at which positions. Never changes."""

    def __init__(self, blocks: Mapping[int, bytes]) -> None:
        self._blocks = dict(blocks)

    @classmethod
    def build(cls, postings: Mapping[int, Sequence[int]]) -> BlockList:
        """``postings``: for each document with the term its positions, ascending."""
        ranges: dict[int, list[int]] = {}
        for doc in sorted(postings):
            positions = postings[doc]
            numbers = ranges.setdefault(doc // RANGE, [])
            numbers += [doc % RANGE, len(positions)]
            previous = 0
            for position in positions:
                numbers.append(position - previous)
                previous = position
        return cls({r: b"".join(map(_encode, numbers)) for r, numbers in ranges.items()})

    @property
    def ranges(self) -> list[int]:
        """The ranges for which there is a block, ascending."""
        return list(self._blocks)

    def decode(self, r: int) -> dict[int, list[int]]:
        """The documents of range ``r`` that have the term, with their positions, in ascending order."""
        meter.decoded += 1
        numbers = iter(_decode(self._blocks[r]))
        postings: dict[int, list[int]] = {}
        for low in numbers:
            position = 0
            positions = postings[RANGE * r + low] = []
            for _ in range(next(numbers)):
                position += next(numbers)
                positions.append(position)
        return postings

    def to_bytes(self) -> bytes:
        parts = [_encode(len(self._blocks))]
        for r, data in self._blocks.items():
            parts += [_encode(r), _encode(len(data)), data]
        return b"".join(parts)

    @classmethod
    def from_bytes(cls, data: bytes) -> BlockList:
        """The inverse of `to_bytes`; it decodes nothing."""
        blocks: dict[int, bytes] = {}
        count, at = _number(data, 0)
        for _ in range(count):
            r, at = _number(data, at)
            size, at = _number(data, at)
            if at + size > len(data):
                raise StorageError("truncated postings")
            blocks[r] = data[at : at + size]
            at += size
        return cls(blocks)


def _encode(number: int) -> bytes:
    out = bytearray()
    while number >= 0x80:
        out.append((number & 0x7F) | 0x80)
        number >>= 7
    out.append(number)
    return bytes(out)


def _number(data: bytes, at: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        if at >= len(data):
            raise StorageError("truncated postings")
        byte = data[at]
        at += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, at
        shift += 7


def _decode(data: bytes) -> list[int]:
    numbers = []
    at = 0
    while at < len(data):
        number, at = _number(data, at)
        numbers.append(number)
    return numbers
