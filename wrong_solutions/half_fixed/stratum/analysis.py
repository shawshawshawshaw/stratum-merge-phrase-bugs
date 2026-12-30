"""The schema, and how field values become terms with positions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import groupby

from .api import DocumentError, Keyword, Number, Schema, Text

Values = dict[str, tuple[str, ...]]


def tokenize(value: str) -> list[str]:
    return ["".join(run).lower() for alnum, run in groupby(value, str.isalnum) if alnum]


@dataclass(frozen=True)
class Analysed:
    """The index view of a document. Fields without a term are left out of ``terms`` and ``lengths``."""

    terms: dict[str, dict[str, list[int]]]
    lengths: dict[str, int]


class Analyzer:
    """A private copy of the schema and everything that is derived from it."""

    def __init__(self, schema: Schema) -> None:
        self.fields: dict[str, Text | Keyword | Number] = {
            name: _private_copy(spec) for name, spec in schema.items()
        }
        self.indexed = tuple(n for n, s in self.fields.items() if not isinstance(s, Number))
        self.keywords = tuple(n for n, s in self.fields.items() if isinstance(s, Keyword))
        self.numbers = tuple(n for n, s in self.fields.items() if isinstance(s, Number))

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
        for name, indexed in self._collect(values).items():
            found: dict[str, list[int]] = {}
            length = self._analyse_field(name, indexed, found)
            if length:
                terms[name] = found
                lengths[name] = length
        return Analysed(terms, lengths)

    def _collect(self, values: Values) -> dict[str, list[str]]:
        """The values to index per field, with those copied from other fields."""
        collected: dict[str, list[str]] = {}
        for name in self.indexed:
            own = values.get(name, ())
            spec = self.fields[name]
            assert isinstance(spec, Text | Keyword)
            for target in (name, *spec.copy_to):
                if own:
                    collected.setdefault(target, []).extend(own)
        return collected

    def _analyse_field(self, name: str, values: list[str], found: dict[str, list[int]]) -> int:
        spec = self.fields[name]
        if isinstance(spec, Keyword):
            for position, value in enumerate(values):
                found.setdefault(value, []).append(position)
            return len(values)
        assert isinstance(spec, Text)
        position = 0
        skipped = 0
        for number, value in enumerate(values):
            if number:
                position += spec.gap
            for token in tokenize(value):
                if token in spec.stopwords:
                    skipped += 1
                else:
                    for term in (token, *spec.synonyms.get(token, ())):
                        found.setdefault(term, []).append(position)
                position += 1
        return position - skipped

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
