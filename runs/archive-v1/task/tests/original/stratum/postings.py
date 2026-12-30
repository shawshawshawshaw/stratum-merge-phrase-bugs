"""Binary encoding: variable length integers, framed files and postings lists."""

from __future__ import annotations

import zlib
from collections.abc import Iterable, Sequence

from .api import StorageError

Postings = dict[int, list[int]]
"""Document number to positions, in ascending order of both."""


class Writer:
    def __init__(self) -> None:
        self.data = bytearray()

    def uint(self, value: int) -> None:
        while value >= 0x80:
            self.data.append((value & 0x7F) | 0x80)
            value >>= 7
        self.data.append(value)

    def sint(self, value: int) -> None:
        self.uint(value << 1 if value >= 0 else (-value << 1) - 1)

    def optional(self, value: int | None) -> None:
        if value is None:
            self.uint(0)
        else:
            self.uint((value << 1 if value >= 0 else (-value << 1) - 1) + 1)

    def blob(self, data: bytes) -> None:
        self.uint(len(data))
        self.data += data

    def text(self, value: str) -> None:
        self.blob(value.encode("utf-8", "surrogatepass"))

    def ascending(self, values: Sequence[int]) -> None:
        """A count and the differences of a non-decreasing sequence of non-negative integers."""
        self.uint(len(values))
        previous = 0
        for value in values:
            self.uint(value - previous)
            previous = value


class Reader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.at = 0

    def uint(self) -> int:
        value = shift = 0
        while True:
            if self.at >= len(self.data):
                raise StorageError("truncated data")
            byte = self.data[self.at]
            self.at += 1
            value |= (byte & 0x7F) << shift
            if byte < 0x80:
                return value
            shift += 7

    def sint(self) -> int:
        return _signed(self.uint())

    def optional(self) -> int | None:
        value = self.uint()
        return None if value == 0 else _signed(value - 1)

    def blob(self) -> bytes:
        size = self.uint()
        end = self.at + size
        if end > len(self.data):
            raise StorageError("truncated data")
        data = self.data[self.at : end]
        self.at = end
        return data

    def text(self) -> str:
        return self.blob().decode("utf-8", "surrogatepass")

    def ascending(self) -> list[int]:
        values = []
        previous = 0
        for _ in range(self.uint()):
            previous += self.uint()
            values.append(previous)
        return values

    def done(self) -> None:
        if self.at != len(self.data):
            raise StorageError("unexpected data at the end")


def _signed(value: int) -> int:
    return -((value + 1) >> 1) if value & 1 else value >> 1


def frame(magic: bytes, body: Writer) -> bytes:
    """A file: magic number, checksum of the body, body."""
    return magic + zlib.crc32(body.data).to_bytes(4, "big") + bytes(body.data)


def unframe(magic: bytes, data: bytes) -> Reader:
    start = len(magic) + 4
    if len(data) < start or not data.startswith(magic):
        raise StorageError("not a file of the expected kind")
    body = data[start:]
    if zlib.crc32(body) != int.from_bytes(data[len(magic) : start], "big"):
        raise StorageError("checksum mismatch")
    return Reader(body)


def encode_postings(postings: Iterable[tuple[int, Sequence[int]]]) -> bytes:
    """Per document: difference of document numbers, term frequency, differences of positions."""
    out = Writer()
    previous = 0
    for doc, positions in postings:
        out.uint(doc - previous)
        previous = doc
        out.ascending(positions)
    return bytes(out.data)


def decode_postings(data: bytes, count: int) -> Postings:
    source = Reader(data)
    postings: Postings = {}
    doc = 0
    for _ in range(count):
        doc += source.uint()
        postings[doc] = source.ascending()
    source.done()
    return postings
