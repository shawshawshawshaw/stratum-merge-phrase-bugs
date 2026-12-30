"""The schema, and how field values become terms with positions."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from itertools import chain, repeat

from .api import DocumentError, Keyword, Number, Schema, Text

Values = dict[str, tuple[str, ...]]


_TOKEN = re.compile(r"[^\W_]+")  # the runs of characters for which `str.isalnum` is true


def tokenize(value: str) -> list[str]:
    return list(map(str.lower, _TOKEN.findall(value)))


@dataclass(frozen=True)
class Analysed:
    """The index view of a document. Fields without a term are left out of ``terms`` and ``lengths``."""

    terms: dict[str, dict[str, list[int]]]
    lengths: dict[str, int]


Summarise = Callable[[Values], Iterable[tuple[str, set[str], int]]]


class Analyzer:
    """A private copy of the schema and everything that is derived from it."""

    def __init__(self, schema: Schema) -> None:
        self.fields: dict[str, Text | Keyword | Number] = {
            name: _private_copy(spec) for name, spec in schema.items()
        }
        self.indexed = tuple(n for n, s in self.fields.items() if not isinstance(s, Number))
        self.keywords = tuple(n for n, s in self.fields.items() if isinstance(s, Keyword))
        self.numbers = tuple(n for n, s in self.fields.items() if isinstance(s, Number))
        sources: dict[str, list[str]] = {name: [] for name in self.indexed}
        for name in self.indexed:
            spec = self.fields[name]
            assert isinstance(spec, Text | Keyword)
            for target in dict.fromkeys(spec.copy_to):
                if target in sources:
                    sources[target].append(name)
        self._sources = sources

    def check(self, key: str, fields: Mapping[str, object]) -> tuple[Values, dict[str, int]]:
        """Validate a document and return private copies of its values and numbers."""
        if not isinstance(key, str):
            raise DocumentError("a key must be a str")
        values: Values = {}
        numbers: dict[str, int] = {}
        for name, value in fields.items():
            spec = self.fields.get(name)
            if spec is None:
                raise DocumentError(f"unknown field: {name!r}")
            if isinstance(spec, Number):
                numbers[name] = self.check_number(name, value)
                continue
            items = [value] if isinstance(value, str) else value
            if not isinstance(items, list) or not all(isinstance(item, str) for item in items):
                raise DocumentError(f"field {name!r} takes a str or a list of str")
            if items:
                values[name] = tuple(str.__str__(item) for item in items)
        return values, numbers

    def check_number(self, name: str, value: object) -> int:
        if not isinstance(self.fields.get(name), Number):
            raise DocumentError(f"not a number field: {name!r}")
        if not isinstance(value, int) or isinstance(value, bool):
            raise DocumentError(f"field {name!r} takes an int")
        return int(value)

    def analyse(self, values: Values) -> Analysed:
        terms: dict[str, dict[str, list[int]]] = {}
        lengths: dict[str, int] = {}
        for name in self.indexed:
            indexed = self._indexed_values(name, values)
            if not indexed:
                continue
            found: dict[str, list[int]] = {}
            length = self._analyse_field(name, indexed, found)
            if length:
                terms[name] = found
                lengths[name] = length
        return Analysed(terms, lengths)

    def summarise(self, values: Values) -> Iterator[tuple[str, set[str], int]]:
        """Each field with a term, its distinct terms and its length: what `analyse` finds, without the
        positions and with no step in Python per token."""
        for name in self.indexed:
            indexed = self._indexed_values(name, values)
            spec = self.fields[name]
            if isinstance(spec, Keyword):
                if indexed:
                    yield name, set(indexed), len(indexed)
                continue
            assert isinstance(spec, Text)
            tokens = list(chain.from_iterable(map(tokenize, indexed)))
            length = len(tokens) - sum(map(spec.stopwords.__contains__, tokens))
            if length:
                terms = set(tokens).difference(spec.stopwords)
                synonyms = chain.from_iterable(map(spec.synonyms.get, terms, repeat(())))
                yield name, terms.union(synonyms), length

    def _indexed_values(self, name: str, values: Values) -> list[str]:
        indexed: list[str] = []
        for source in self.indexed:
            if source == name or source in self._sources[name]:
                indexed.extend(values.get(source, ()))
        return indexed

    def _analyse_field(self, name: str, values: list[str], found: dict[str, list[int]]) -> int:
        spec = self.fields[name]
        if isinstance(spec, Keyword):
            for position, value in enumerate(values):
                found.setdefault(value, []).append(position)
            return len(values)
        assert isinstance(spec, Text)
        length = 0
        position = -1
        for value in values:
            tokens = tokenize(value)
            if not tokens:
                continue
            if position >= 0:
                position += max(spec.gap, 0)  # positions have to stay increasing
            for token in tokens:
                position += 1
                if token in spec.stopwords:
                    continue
                length += 1
                for term in {token, *spec.synonyms.get(token, ())}:
                    found.setdefault(term, []).append(position)
        return length

    def phrase_terms(self, name: str, text: str) -> list[tuple[str, int]]:
        """The terms of a phrase with their positions in it."""
        spec = self.fields[name]
        if not isinstance(spec, Text):
            return [(text, 0)]
        return [(token, q) for q, token in enumerate(tokenize(text)) if token not in spec.stopwords]


def _private_copy(spec: Text | Keyword | Number) -> Text | Keyword | Number:
    if isinstance(spec, Text):
        return Text(
            stopwords=frozenset(spec.stopwords),
            synonyms={token: tuple(entries) for token, entries in spec.synonyms.items()},
            gap=spec.gap,
            copy_to=tuple(spec.copy_to),
        )
    if isinstance(spec, Keyword):
        return Keyword(copy_to=tuple(spec.copy_to))
    return spec
