"""A naive model of docs/CONTRACT.md, written to be obviously right rather than fast.

The state is a list of documents in insertion order. Statistics are counted directly and phrases are
matched by trying every placement, so the data fed to it has to stay small.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace

from stratum.api import (
    K1,
    B,
    Bool,
    CommitError,
    DocumentError,
    Fields,
    Hit,
    Keyword,
    Number,
    Phrase,
    Query,
    QueryError,
    Range,
    Schema,
    Sort,
    Term,
    Text,
)

Occurrences = Mapping[str, set[int]]
PhraseTerms = Sequence[tuple[str, int]]
Frequency = Callable[[PhraseTerms, Occurrences, int], int]
Got = dict[str, str | int | list[str]]


@dataclass(frozen=True)
class Analysis:
    terms: dict[str, set[int]]
    length: int


@dataclass(frozen=True)
class Doc:
    key: str
    values: Mapping[str, tuple[str, ...]]
    numbers: Mapping[str, int]
    # Analysis depends on the text only, so copies with other numbers may share it.
    cache: dict[str, Analysis] = field(default_factory=dict, compare=False, repr=False)


def make_doc(schema: Schema, key: str, fields: Fields) -> Doc:
    values: dict[str, tuple[str, ...]] = {}
    numbers: dict[str, int] = {}
    for name, value in fields.items():
        spec = schema.get(name)
        if spec is None:
            raise DocumentError(name)
        if isinstance(spec, Number):
            if not isinstance(value, int) or isinstance(value, bool):
                raise DocumentError(name)
            numbers[name] = value
        elif isinstance(value, str):
            values[name] = (value,)
        elif isinstance(value, list) and all(isinstance(item, str) for item in value):
            if value:
                values[name] = tuple(value)
        else:
            raise DocumentError(name)
    return Doc(key, values, numbers)


def tokenize(text: str) -> list[str]:
    return ["".join(run).lower() for alnum, run in itertools.groupby(text, str.isalnum) if alnum]


def analyse(schema: Schema, doc: Doc, name: str) -> Analysis:
    if name not in doc.cache:
        spec = schema[name]
        assert not isinstance(spec, Number)
        indexed = list(doc.values.get(name, ()))
        for source, other in schema.items():
            if not isinstance(other, Number) and name in other.copy_to:
                indexed.extend(doc.values.get(source, ()))
        terms: dict[str, set[int]] = {}
        last: int | None = None
        for value in indexed:
            tokens = tokenize(value) if isinstance(spec, Text) else [value]
            if not tokens:
                continue
            gap = spec.gap if isinstance(spec, Text) else 0
            start = 0 if last is None else last + 1 + gap
            for position, token in enumerate(tokens, start):
                if isinstance(spec, Text):
                    if token in spec.stopwords:
                        continue
                    for term in {token, *spec.synonyms.get(token, ())}:
                        terms.setdefault(term, set()).add(position)
                else:
                    terms.setdefault(token, set()).add(position)
            last = start + len(tokens) - 1
        doc.cache[name] = Analysis(terms, len(set().union(*terms.values())))
    return doc.cache[name]


def phrase_terms(spec: Text | Keyword, text: str) -> list[tuple[str, int]]:
    if isinstance(spec, Keyword):
        return [(text, 0)]
    return [(token, q) for q, token in enumerate(tokenize(text)) if token not in spec.stopwords]


def phrase_frequency(terms: PhraseTerms, occurrences: Occurrences, slop: int) -> int:
    starts = set()
    for placement in itertools.product(*(sorted(occurrences.get(term, ())) for term, _ in terms)):
        taken = {(term, p) for (term, _), p in zip(terms, placement, strict=True)}
        if len(taken) < len(terms):
            continue
        shifts = [p - q for (_, q), p in zip(terms, placement, strict=True)]
        if max(shifts) - min(shifts) <= slop:
            starts.add(min(shifts))
    return len(starts)


def validate(schema: Schema, query: Query) -> None:
    if isinstance(query, Bool):
        for clause in (*query.must, *query.should, *query.must_not, *query.filter):
            validate(schema, clause)
    elif isinstance(query, Range):
        if not isinstance(schema.get(query.field), Number):
            raise QueryError(query.field)
    else:
        if not isinstance(schema.get(query.field), Text | Keyword):
            raise QueryError(query.field)
        if isinstance(query, Phrase) and query.slop < 0:
            raise QueryError("slop")


class Snapshot:
    """What a searcher of one state must answer."""

    def __init__(self, schema: Schema, docs: Sequence[Doc], frequency: Frequency = phrase_frequency) -> None:
        self.schema = schema
        self.docs = tuple(docs)
        self.frequency = frequency
        self._stats: dict[str, tuple[int, float, dict[str, int]]] = {}

    def stats(self, name: str) -> tuple[int, float, dict[str, int]]:
        """N, A and df of one field."""
        if name not in self._stats:
            found = [analyse(self.schema, doc, name) for doc in self.docs]
            lengths = [a.length for a in found if a.length > 0]
            df: dict[str, int] = {}
            for analysis in found:
                for term in analysis.terms:
                    df[term] = df.get(term, 0) + 1
            self._stats[name] = (len(lengths), sum(lengths) / len(lengths) if lengths else 0.0, df)
        return self._stats[name]

    def _bm25(self, name: str, doc: Doc, terms: Sequence[str], f: int) -> float:
        n, average, df = self.stats(name)
        length = analyse(self.schema, doc, name).length
        idf = sum(math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5)) for t in terms)
        return idf * (f * (K1 + 1) / (f + K1 * (1 - B + B * length / average)))

    def weight(self, query: Query, doc: Doc) -> float | None:
        """The weight of a valid query for one document, None if it does not match."""
        if isinstance(query, Term):
            positions = analyse(self.schema, doc, query.field).terms.get(query.text)
            return None if positions is None else self._bm25(query.field, doc, [query.text], len(positions))
        if isinstance(query, Phrase):
            spec = self.schema[query.field]
            assert not isinstance(spec, Number)
            terms = phrase_terms(spec, query.text)
            occurrences = analyse(self.schema, doc, query.field).terms
            if not terms or any(term not in occurrences for term, _ in terms):
                return None
            f = self.frequency(terms, occurrences, query.slop)
            return self._bm25(query.field, doc, [t for t, _ in terms], f) if f else None
        if isinstance(query, Range):
            number = doc.numbers.get(query.field)
            if number is None:
                return None
            if query.low is not None and number < query.low:
                return None
            return None if query.high is not None and number > query.high else 0.0
        must = [self.weight(q, doc) for q in query.must]
        should = [self.weight(q, doc) for q in query.should]
        if any(w is None for w in must) or any(self.weight(q, doc) is None for q in query.filter):
            return None
        if any(self.weight(q, doc) is not None for q in query.must_not):
            return None
        if not query.must and not query.filter and should and all(w is None for w in should):
            return None
        return sum((w for w in must + should if w is not None), 0.0)

    def matching(self, query: Query) -> list[tuple[Doc, float]]:
        """Matching documents with their weights, in insertion order."""
        validate(self.schema, query)
        weighed = ((doc, self.weight(query, doc)) for doc in self.docs)
        return [(doc, w) for doc, w in weighed if w is not None]

    def ranking(self, query: Query, sort: Sort | None = None) -> list[Hit]:
        if sort is not None and (
            not isinstance(self.schema.get(sort[0]), Number) or sort[1] not in ("asc", "desc")
        ):
            raise QueryError("sort")
        hits = [
            Hit(doc.key, round(w, 6), None if sort is None else doc.numbers.get(sort[0]))
            for doc, w in self.matching(query)
        ]
        # list.sort is stable, so equal ones stay in insertion order.
        if sort is None:
            hits.sort(key=lambda h: -h.score)
        else:
            sign = 1 if sort[1] == "asc" else -1
            hits.sort(key=lambda h: (h.value is None, 0 if h.value is None else sign * h.value))
        return hits

    def count(self, query: Query) -> int:
        return len(self.matching(query))

    def get(self, key: str) -> Got | None:
        for doc in self.docs:
            if doc.key == key:
                got: Got = {name: list(values) for name, values in doc.values.items()}
                got.update(doc.numbers)
                return got
        return None

    def facet(self, name: str, query: Query) -> dict[str, int]:
        if not isinstance(self.schema.get(name), Keyword):
            raise QueryError(name)
        counts: dict[str, int] = {}
        for doc, _ in self.matching(query):
            for value in analyse(self.schema, doc, name).terms:
                counts[value] = counts.get(value, 0) + 1
        return counts


class Model:
    """The state of an index, its commits and its holds. Segments and files do not exist here."""

    def __init__(self, schema: Schema) -> None:
        self.schema = schema
        self.docs: list[Doc] = []
        self.commits: dict[int, tuple[Doc, ...]] = {}
        self.last = 0
        self.pending: tuple[Doc, ...] | None = None
        self.held: set[int] = set()

    def born(self, generation: int) -> None:
        self.last = generation
        self.commits[generation] = ()

    def find(self, key: str) -> int | None:
        return next((i for i, doc in enumerate(self.docs) if doc.key == key), None)

    def put(self, key: str, fields: Fields) -> None:
        doc = make_doc(self.schema, key, fields)
        self.delete(key)
        self.docs.append(doc)

    def set_number(self, key: str, name: str, value: int | None) -> bool:
        if not isinstance(self.schema.get(name), Number):
            raise DocumentError(name)
        if value is not None and (not isinstance(value, int) or isinstance(value, bool)):
            raise DocumentError(name)
        at = self.find(key)
        if at is None:
            return False
        numbers = {n: v for n, v in self.docs[at].numbers.items() if n != name}
        if value is not None:
            numbers[name] = value
        self.docs[at] = replace(self.docs[at], numbers=numbers)
        return True

    def delete(self, key: str) -> bool:
        at = self.find(key)
        if at is not None:
            del self.docs[at]
        return at is not None

    def delete_where(self, query: Query) -> int:
        gone = {doc.key for doc, _ in self.snapshot().matching(query)}
        self.docs = [doc for doc in self.docs if doc.key not in gone]
        return len(gone)

    def snapshot(self) -> Snapshot:
        return Snapshot(self.schema, self.docs)

    def prepare(self) -> None:
        if self.pending is not None:
            raise CommitError("a commit is pending")
        self.pending = tuple(self.docs)

    def publish(self, generation: int) -> None:
        if self.pending is None:
            raise CommitError("no commit is pending")
        self.commits[generation] = self.pending
        self.last = generation
        self.pending = None

    def cancel(self) -> None:
        if self.pending is None:
            raise CommitError("no commit is pending")
        self.pending = None

    def rollback(self) -> None:
        self.docs = list(self.commits[self.last])
        self.pending = None

    def hold(self) -> int:
        self.held.add(self.last)
        return self.last

    def release(self, generation: int) -> None:
        if generation not in self.held:
            raise CommitError("not held")
        self.held.remove(generation)

    def reopen(self, generation: int) -> None:
        """A new Index on the directory: the commit's state, nothing pending, no holds."""
        self.last = generation
        self.held = set()
        self.rollback()
