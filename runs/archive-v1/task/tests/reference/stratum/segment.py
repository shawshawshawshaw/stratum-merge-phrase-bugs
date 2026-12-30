"""Immutable segments: term dictionaries, postings, columns and stored values."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .analysis import Analysed, Values
from .api import StorageError
from .postings import Postings, Writer, decode_postings, encode_postings, frame, unframe

MAGIC = b"SSEG1"


@dataclass(frozen=True)
class TermInfo:
    """One dictionary entry. ``max_tf`` and ``min_length`` bound the score of every document of the list."""

    doc_count: int
    max_tf: int
    min_length: int
    data: bytes


def term_info(postings: Sequence[tuple[int, Sequence[int]]], lengths: Sequence[int]) -> TermInfo:
    return TermInfo(
        len(postings),
        max(len(positions) for _, positions in postings),
        min(lengths[doc] for doc, _ in postings),
        encode_postings(postings),
    )


@dataclass(frozen=True)
class KeywordColumn:
    """The distinct values of a field in sorted order, and per document the ordinals it has."""

    values: list[str]
    ords: list[tuple[int, ...]]


class Segment:
    """Documents are numbered from 0 in insertion order. Nothing here changes after construction."""

    def __init__(
        self,
        keys: list[str],
        seqs: list[int],
        stored: dict[str, list[tuple[str, ...]]],
        numbers: dict[str, list[int | None]],
        lengths: dict[str, list[int]],
        terms: dict[str, dict[str, TermInfo]],
        keywords: dict[str, KeywordColumn],
        name: str = "",
    ) -> None:
        self.name = name  # the file it is in; empty for the view of the buffer
        self.keys = keys
        self.seqs = seqs
        self.stored = stored
        self.numbers = numbers
        self.lengths = lengths
        self.terms = terms
        self.keywords = keywords
        self.doc_of = {key: doc for doc, key in enumerate(keys)}
        self.min_seq = seqs[0] if seqs else 0
        self.length_totals = {name: sum(column) for name, column in lengths.items()}
        self.length_counts = {name: sum(1 for n in column if n) for name, column in lengths.items()}
        self._decoded: dict[tuple[str, str], Postings] = {}

    def __len__(self) -> int:
        return len(self.keys)

    def info(self, field: str, term: str) -> TermInfo | None:
        return self.terms.get(field, {}).get(term)

    def postings(self, field: str, term: str) -> Postings | None:
        found = self._decoded.get((field, term))
        if found is None:
            info = self.info(field, term)
            if info is None:
                return None
            found = self._decoded[field, term] = decode_postings(info.data, info.doc_count)
        return found

    def encode(self) -> bytes:
        out = Writer()
        out.uint(len(self))
        for key in self.keys:
            out.text(key)
        out.ascending(self.seqs)
        out.uint(len(self.numbers))
        for name, numbers in self.numbers.items():
            out.text(name)
            for number in numbers:
                out.optional(number)
        out.uint(len(self.stored))
        for name, stored in self.stored.items():
            out.text(name)
            for values in stored:
                out.uint(len(values))
                for value in values:
                    out.text(value)
        out.uint(len(self.terms))
        for name, dictionary in self.terms.items():
            out.text(name)
            for length in self.lengths[name]:
                out.uint(length)
            out.uint(len(dictionary))
            for term, info in sorted(dictionary.items()):
                out.text(term)
                out.uint(info.doc_count)
                out.uint(info.max_tf)
                out.uint(info.min_length)
                out.blob(info.data)
        out.uint(len(self.keywords))
        for name, column in self.keywords.items():
            out.text(name)
            out.uint(len(column.values))
            for value in column.values:
                out.text(value)
            for ords in column.ords:
                out.ascending(ords)
        return frame(MAGIC, out)

    @classmethod
    def decode(cls, name: str, data: bytes) -> Segment:
        """Raise `StorageError` for a damaged or truncated file."""
        source = unframe(MAGIC, data)
        count = source.uint()
        if count > len(data):
            raise StorageError("impossible document count")
        keys = [source.text() for _ in range(count)]
        seqs = source.ascending()
        numbers = {source.text(): [source.optional() for _ in range(count)] for _ in range(source.uint())}
        stored: dict[str, list[tuple[str, ...]]] = {}
        for _ in range(source.uint()):
            field = source.text()
            stored[field] = [tuple(source.text() for _ in range(source.uint())) for _ in range(count)]
        lengths: dict[str, list[int]] = {}
        terms: dict[str, dict[str, TermInfo]] = {}
        for _ in range(source.uint()):
            field = source.text()
            lengths[field] = [source.uint() for _ in range(count)]
            terms[field] = {
                source.text(): TermInfo(source.uint(), source.uint(), source.uint(), source.blob())
                for _ in range(source.uint())
            }
        keywords: dict[str, KeywordColumn] = {}
        for _ in range(source.uint()):
            field = source.text()
            values = [source.text() for _ in range(source.uint())]
            keywords[field] = KeywordColumn(values, [tuple(source.ascending()) for _ in range(count)])
        source.done()
        return cls(keys, seqs, stored, numbers, lengths, terms, keywords, name)


@dataclass(frozen=True)
class Document:
    """An analysed document on its way into a segment."""

    key: str
    seq: int
    values: Values
    numbers: dict[str, int]
    analysed: Analysed


class SegmentBuilder:
    def __init__(self, indexed: Iterable[str], keywords: Iterable[str], numbers: Iterable[str]) -> None:
        self._indexed = tuple(indexed)
        self._keywords = tuple(keywords)
        self._numbers = tuple(numbers)

    def build(self, documents: Sequence[Document]) -> Segment:
        """``documents`` have to be in ascending order of ``seq``."""
        stored = {name: [d.values.get(name, ()) for d in documents] for name in self._indexed}
        numbers = {name: [d.numbers.get(name) for d in documents] for name in self._numbers}
        lengths = {name: [d.analysed.lengths.get(name, 0) for d in documents] for name in self._indexed}
        terms: dict[str, dict[str, TermInfo]] = {}
        for name in self._indexed:
            inverted: dict[str, list[tuple[int, list[int]]]] = {}
            for doc, document in enumerate(documents):
                for term, positions in document.analysed.terms.get(name, {}).items():
                    inverted.setdefault(term, []).append((doc, positions))
            terms[name] = {term: term_info(entries, lengths[name]) for term, entries in inverted.items()}
        keywords = {}
        for name in self._keywords:
            values = sorted(terms[name])
            ordinal = {value: number for number, value in enumerate(values)}
            ords = [tuple(sorted(ordinal[t] for t in d.analysed.terms.get(name, ()))) for d in documents]
            keywords[name] = KeywordColumn(values, ords)
        return Segment(
            [d.key for d in documents],
            [d.seq for d in documents],
            stored,
            numbers,
            lengths,
            terms,
            keywords,
        )
