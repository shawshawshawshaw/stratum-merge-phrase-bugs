"""Immutable segments: term dictionaries with their postings, columns and stored values."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .analysis import Analysed, Summarise, Values
from .api import StorageError
from .codec import Writer, frame, unframe
from .postings import TermPostings

MAGIC = b"SSEG1"


@dataclass(frozen=True)
class NumberOrder:
    """The documents of a column by number in both directions, equal ones in document order, and the rest.
    ``values`` are the numbers in ascending order."""

    ascending: list[int]
    values: list[int]
    descending: list[int]
    missing: list[int]

    @classmethod
    def build(cls, column: Sequence[int | None]) -> NumberOrder:
        numbers = {doc: value for doc, value in enumerate(column) if value is not None}
        missing = [doc for doc, value in enumerate(column) if value is None]
        # A reverse sort keeps equal items in their order.
        number = numbers.__getitem__
        ascending = sorted(numbers, key=number)
        return cls(
            ascending, [numbers[d] for d in ascending], sorted(numbers, key=number, reverse=True), missing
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
        terms: dict[str, dict[str, TermPostings]],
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
        # A number for every term of every field, and the orders for sorting: made now, so no search has to.
        self.term_numbers: dict[str, dict[str, int]] = {}
        first = 0
        for field, dictionary in terms.items():
            self.term_numbers[field] = dict(
                zip(dictionary, range(first, first + len(dictionary)), strict=True)
            )
            first += len(dictionary)
        self.orders = {field: NumberOrder.build(column) for field, column in numbers.items()}
        self.length_totals = {name: sum(column) for name, column in lengths.items()}
        self.length_counts = {name: sum(1 for n in column if n) for name, column in lengths.items()}

        self.terms_of: list[list[int]] = []  # per document the numbers of its terms, ascending

    def __len__(self) -> int:
        return len(self.keys)

    def note_terms(self, summarise: Summarise) -> None:
        """Fill ``terms_of``; before the first deletion, whose work must not depend on how long words are."""
        self.terms_of = [
            sorted(
                self.term_numbers[name][term]
                for name, terms, _ in summarise(self.values(doc))
                for term in terms
            )
            for doc in range(len(self))
        ]

    def info(self, field: str, term: str) -> TermPostings | None:
        return self.terms.get(field, {}).get(term)

    def values(self, doc: int) -> Values:
        """The stored values of a document."""
        return {name: column[doc] for name, column in self.stored.items() if column[doc]}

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
                info.write(out)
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
        terms: dict[str, dict[str, TermPostings]] = {}
        for _ in range(source.uint()):
            field = source.text()
            lengths[field] = [source.uint() for _ in range(count)]
            terms[field] = {source.text(): TermPostings.read(source) for _ in range(source.uint())}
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
        terms: dict[str, dict[str, TermPostings]] = {}
        for name in self._indexed:
            inverted: dict[str, dict[int, list[int]]] = {}
            for doc, document in enumerate(documents):
                for term, positions in document.analysed.terms.get(name, {}).items():
                    inverted.setdefault(term, {})[doc] = positions
            terms[name] = {term: TermPostings.build(found, lengths[name]) for term, found in inverted.items()}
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
