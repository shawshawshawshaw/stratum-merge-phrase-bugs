"""The vocabulary of the public interface: schema, queries, results and errors."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

K1 = 1.2
B = 0.75

Fields = Mapping[str, str | int | list[str]]
Sort = tuple[str, Literal["asc", "desc"]]


class StratumError(Exception):
    """Base class of all errors raised on purpose."""


class DocumentError(StratumError):
    """A document or a number does not fit the schema."""


class QueryError(StratumError):
    """A query, a sort order or a facet does not fit the schema."""


class MergeError(StratumError):
    """A merge cannot be started or finished."""


class CommitError(StratumError):
    """The commit calls were used out of order, or a generation is unknown."""


class StorageError(StratumError):
    """The directory could not carry out an operation."""


@dataclass(frozen=True)
class Text:
    """A field whose values are split into tokens."""

    stopwords: frozenset[str] = frozenset()
    synonyms: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    gap: int = 100
    copy_to: tuple[str, ...] = ()


@dataclass(frozen=True)
class Keyword:
    """A field whose values are single tokens, taken as they are."""

    copy_to: tuple[str, ...] = ()


@dataclass(frozen=True)
class Number:
    """A field with at most one integer."""


Schema = Mapping[str, Text | Keyword | Number]


@dataclass(frozen=True)
class Config:
    """``buffer_docs``: `put` flushes at this size. ``max_segments``: what `maybe_merge` aims for."""

    buffer_docs: int = 1000
    max_segments: int = 8


@dataclass(frozen=True)
class Term:
    field: str
    text: str


@dataclass(frozen=True)
class Phrase:
    field: str
    text: str
    slop: int = 0


@dataclass(frozen=True)
class Range:
    field: str
    low: int | None = None
    high: int | None = None


@dataclass(frozen=True)
class Bool:
    must: tuple[Query, ...] = ()
    should: tuple[Query, ...] = ()
    must_not: tuple[Query, ...] = ()
    filter: tuple[Query, ...] = ()


Query = Term | Phrase | Range | Bool


@dataclass(frozen=True)
class Hit:
    """``value`` is the sort value, None without ``sort`` or if the document has none."""

    key: str
    score: float
    value: int | None = None


@dataclass(frozen=True)
class SegmentInfo:
    """``docs`` counts what is stored, ``live`` what still belongs to the index."""

    name: str
    docs: int
    live: int
