"""A naive model of docs/CONTRACT.md, written to be obviously right rather than fast.

The state is a list of documents in insertion order. Statistics are counted directly and phrases are
matched by trying every placement, so the data fed to it has to stay small. For §8 it also follows which
documents each segment stores, and counts from that how many blocks a call may decode.
"""

from __future__ import annotations

import collections
import itertools
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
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
from stratum.blocks import RANGE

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
    # Which put stored it: later puts have greater numbers, set_number keeps it.
    serial: int = field(default=0, compare=False)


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
        self.puts = 0

    def born(self, generation: int) -> None:
        self.last = generation
        self.commits[generation] = ()

    def find(self, key: str) -> int | None:
        return next((i for i, doc in enumerate(self.docs) if doc.key == key), None)

    def put(self, key: str, fields: Fields) -> None:
        doc = make_doc(self.schema, key, fields)
        self.delete(key)
        self.puts += 1
        self.docs.append(replace(doc, serial=self.puts))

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


# ---------------------------------------------------------------------------------------------------------
# §8 Decoded blocks. A segment is the documents it stores, in the order of their numbers.

Segments = dict[str, tuple[Doc, ...]]
Infos = Mapping[str, tuple[int, int]]  # name -> (docs, live), as segments() reports them
CHOICES = 24  # compositions kept at once; beyond that nothing is claimed about the segments


def ranges(stored: Sequence[Doc]) -> list[Sequence[Doc]]:
    return [stored[at : at + RANGE] for at in range(0, len(stored), RANGE)]


def has_block(schema: Schema, docs: Sequence[Doc], name: str, term: str) -> bool:
    """§8: "A term has a block for a range if at least one document stored there has the term"."""
    return any(term in analyse(schema, doc, name).terms for doc in docs)


def query_terms(schema: Schema, query: Query) -> set[tuple[str, str]]:
    """§8: "all terms that occur anywhere in the query, must_not included, each counted once"."""
    if isinstance(query, Term):
        return {(query.field, query.text)}
    if isinstance(query, Phrase):
        spec = schema[query.field]
        assert not isinstance(spec, Number)
        return {(query.field, term) for term, _ in phrase_terms(spec, query.text)}
    if isinstance(query, Range):
        return set()
    clauses = (*query.must, *query.should, *query.must_not, *query.filter)
    return set().union(*(query_terms(schema, q) for q in clauses))


def can_match(snap: Snapshot, query: Query, docs: Sequence[Doc], live: Mapping[int, Doc]) -> bool:
    """§8 "can match", for the documents of one range; ``live`` maps serials to current documents."""
    if not any(doc.serial in live for doc in docs):
        return False
    if isinstance(query, Term):
        return has_block(snap.schema, docs, query.field, query.text)
    if isinstance(query, Phrase):
        terms = query_terms(snap.schema, query)
        return bool(terms) and all(has_block(snap.schema, docs, name, term) for name, term in terms)
    if isinstance(query, Range):
        return any(snap.weight(query, live[doc.serial]) is not None for doc in docs if doc.serial in live)
    if not all(can_match(snap, q, docs, live) for q in (*query.must, *query.filter)):
        return False
    if query.must or query.filter or not query.should:
        return True
    return any(can_match(snap, q, docs, live) for q in query.should)


def ceiling(snap: Snapshot, query: Query, docs: Sequence[Doc], live: Mapping[int, Doc]) -> float:
    """§8 "ceiling" of a query that can match in the range."""
    if isinstance(query, Range):
        return 0.0
    if isinstance(query, Bool):
        should = [q for q in query.should if can_match(snap, q, docs, live)]
        return sum((ceiling(snap, q, docs, live) for q in (*query.must, *should)), 0.0)
    spec = snap.schema[query.field]
    assert not isinstance(spec, Number)
    n, average, df = snap.stats(query.field)
    # §8: "if N is 0 for its field, the ceiling of a Term or Phrase is 0"
    if not n:
        return 0.0

    def idf(term: str) -> float:
        return math.log(1 + (n - df.get(term, 0) + 0.5) / (df.get(term, 0) + 0.5))

    if isinstance(query, Phrase):
        return sum(idf(term) for term, _ in phrase_terms(spec, query.text)) * (K1 + 1)
    best = 0.0
    for doc in docs:
        analysis = analyse(snap.schema, doc, query.field)
        if query.text in analysis.terms:
            f, length = len(analysis.terms[query.text]), analysis.length
            best = max(best, idf(query.text) * f * (K1 + 1) / (f + K1 * (1 - B + B * length / average)))
    return best


def block_limit(
    snap: Snapshot,
    segments: Segments,
    query: Query,
    wanted: Callable[[Sequence[Doc], Mapping[int, Doc]], bool] | None = None,
) -> int:
    """The blocks of the query in the ranges where it can match (and that ``wanted`` accepts)."""
    live = {doc.serial: doc for doc in snap.docs}
    terms = query_terms(snap.schema, query)
    total = 0
    for stored in segments.values():
        for docs in ranges(stored):
            if can_match(snap, query, docs, live) and (wanted is None or wanted(docs, live)):
                total += sum(has_block(snap.schema, docs, name, term) for name, term in terms)
    return total


def search_limit(
    snap: Snapshot,
    segments: Segments,
    query: Query,
    limit: int,
    hits: Sequence[Hit],
    sort: Sort | None,
    after: Hit | None,
) -> int:
    """§8: what `search` may have decoded to return ``hits``."""
    full = len(hits) == limit
    if sort is None:

        def high_enough(docs: Sequence[Doc], live: Mapping[int, Doc]) -> bool:
            return not full or ceiling(snap, query, docs, live) >= hits[-1].score - 0.000002

        return block_limit(snap, segments, query, high_enough)

    name, sign = sort[0], 1 if sort[1] == "asc" else -1

    def place(doc: Doc) -> tuple[bool, int, int]:
        number = doc.numbers.get(name)
        return (number is None, 0 if number is None else sign * number, doc.serial)

    by_key = {doc.key: doc for doc in snap.docs}
    first = None if after is None else place(by_key[after.key])
    last = place(by_key[hits[-1].key]) if full else None

    def has_candidate(docs: Sequence[Doc], live: Mapping[int, Doc]) -> bool:
        """§8: "by its number and insertion order alone" behind ``after`` and not behind the last hit."""
        places = (place(live[doc.serial]) for doc in docs if doc.serial in live)
        return any((first is None or p > first) and (last is None or p <= last) for p in places)

    return block_limit(snap, segments, query, has_candidate)


def merge_bound(schema: Schema, docs: Sequence[Doc]) -> int:
    """No segment of these documents has more blocks, in whatever order they come."""
    found = collections.Counter(
        (name, term)
        for name, spec in schema.items()
        if not isinstance(spec, Number)
        for doc in docs
        for term in analyse(schema, doc, name).terms
    )
    return sum(min(n, (len(docs) + RANGE - 1) // RANGE) for n in found.values())


def block_total(schema: Schema, segments: Segments, query: Query) -> int:
    """All blocks of the query's terms, wherever the query can or cannot match."""
    terms = query_terms(schema, query)
    return sum(
        has_block(schema, docs, name, term)
        for stored in segments.values()
        for docs in ranges(stored)
        for name, term in terms
    )


def merge_limit(schema: Schema, inputs: Iterable[Sequence[Doc]]) -> int:
    """§8: "the number of all blocks in the merged segments"."""
    total = 0
    for stored in inputs:
        for docs in ranges(stored):
            total += len(
                {
                    (name, term)
                    for name, spec in schema.items()
                    if not isinstance(spec, Number)
                    for doc in docs
                    for term in analyse(schema, doc, name).terms
                }
            )
    return total


class Layout:
    """Which documents the segments store, as far as segments() and the calls made so far tell.

    Several compositions can fit what was seen. All are kept, and a limit is the largest among them; none
    left means that nothing is claimed.
    """

    def __init__(self, choices: Sequence[Segments] = ({},)) -> None:
        self.choices = [dict(c) for c in choices]

    def copy(self) -> Layout:
        return Layout(self.choices)

    def _keep(self, found: Iterable[Segments]) -> None:
        unique: list[Segments] = []
        for segments in found:
            if segments not in unique:
                unique.append(segments)
            if len(unique) > CHOICES:
                unique = []
                break
        self.choices = unique

    @staticmethod
    def _fits(stored: Sequence[Doc], info: tuple[int, int], live: set[int]) -> bool:
        return info == (len(stored), sum(doc.serial in live for doc in stored))

    def _kept(self, segments: Segments, infos: Infos, live: set[int], gone: Iterable[str]) -> Segments | None:
        """The segments that stay; only ones without live documents may have vanished (§6)."""
        out: Segments = {}
        for name, stored in segments.items():
            if name in gone:
                continue
            if name in infos:
                if not self._fits(stored, infos[name], live):
                    return None
                out[name] = stored
            elif any(doc.serial in live for doc in stored):
                return None
        return out

    def observe(self, infos: Infos, before: Sequence[Doc], after: Sequence[Doc]) -> None:
        """After any call but a merge step: a new segment is the buffer, before or after the call (§8)."""
        live = {doc.serial for doc in after}
        found = []
        for segments in self.choices:
            kept = self._kept(segments, infos, live, ())
            fresh = [name for name in infos if name not in segments]
            if kept is None or len(fresh) > 1:
                continue
            if not fresh:
                found.append(kept)
                continue
            stored = {doc.serial for docs in segments.values() for doc in docs}
            for state in (after, before):
                buffer = tuple(doc for doc in state if doc.serial not in stored)
                if self._fits(buffer, infos[fresh[0]], live):
                    found.append({**kept, fresh[0]: buffer})
        self._keep(found)

    def merged(self, infos: Infos, state: Sequence[Doc], names: Sequence[str], at_begin: set[int]) -> None:
        """After finish_merge. §6: the new segment "stores exactly the documents that were live in them at
        begin_merge"."""
        live = {doc.serial for doc in state}
        found = []
        for segments in self.choices:
            if any(name not in segments for name in names):
                continue
            inputs = [doc for name in names for doc in segments[name] if doc.serial in at_begin]
            output = tuple(sorted(inputs, key=lambda doc: doc.serial))
            kept = self._kept(segments, infos, live, names)
            fresh = [name for name in infos if name not in segments]
            if kept is None or len(fresh) > 1:
                continue
            if fresh and self._fits(output, infos[fresh[0]], live):
                found.append({**kept, fresh[0]: output})
            elif not fresh and not any(doc.serial in live for doc in output):
                found.append(kept)
        self._keep(found)

    def merged_somehow(self, schema: Schema, infos: Infos, state: Sequence[Doc]) -> int | None:
        """After maybe_merge: find which segments went into which. Returns what it may have decoded."""
        live = {doc.serial for doc in state}
        found: list[Segments] = []
        limit: int | None = None
        for segments in self.choices:
            gone = [name for name in segments if name not in infos]
            fresh = [name for name in infos if name not in segments]
            kept = self._kept(segments, infos, live, gone)
            if kept is None or any(infos[name][0] != infos[name][1] for name in fresh):
                continue
            used = [name for name in gone if any(doc.serial in live for doc in segments[name])]
            dead = [segments[name] for name in gone if name not in used]
            if len(fresh) ** len(used) > 5000:
                continue
            for targets in itertools.product(fresh, repeat=len(used)):
                groups = {
                    name: [segments[u] for u, t in zip(used, targets, strict=True) if t == name]
                    for name in fresh
                }
                outputs = {
                    name: tuple(sorted((d for s in g for d in s if d.serial in live), key=lambda d: d.serial))
                    for name, g in groups.items()
                }
                if any(len(outputs[name]) != infos[name][0] for name in fresh):
                    continue
                found.append({**kept, **outputs})
                # Every input is read once. With more than two, merges may follow one another, and each
                # intermediate segment, which holds live documents only, is read once more.
                allowed = merge_limit(schema, [segments[name] for name in gone])
                for group in groups.values():
                    again = max(0, len(group) + len(dead) - 2)
                    allowed += again * merge_bound(schema, [d for s in group for d in s if d.serial in live])
                limit = allowed if limit is None else max(limit, allowed)
                if len(found) > CHOICES:
                    break
        self._keep(found)
        return limit if self.choices else None

    def restored(self, infos: Infos, state: Sequence[Doc], committed: Layout) -> None:
        """After rollback or open: the segments of the commit, perhaps under other names."""
        live = {doc.serial for doc in state}
        found: list[Segments] = []
        for segments in committed.choices:
            stored = {doc.serial for docs in segments.values() for doc in docs}
            rest = tuple(doc for doc in state if doc.serial not in stored)
            # A commit need not have flushed: what was still in the buffer may be a segment now, or not.
            sources = list(segments.values()) + ([rest] if rest else [])
            needed = {i for i, docs in enumerate(segments.values()) if any(d.serial in live for d in docs)}
            options = [
                [i for i, docs in enumerate(sources) if self._fits(docs, info, live)]
                for info in infos.values()
            ]
            names = list(segments)
            for at, name in enumerate(infos):
                if name in segments and names.index(name) in options[at]:
                    options[at] = [names.index(name)]
            if math.prod(len(o) for o in options) > 5000:
                continue
            for chosen in itertools.product(*options):
                if len(set(chosen)) == len(chosen) and needed <= set(chosen):
                    found.append({name: sources[i] for name, i in zip(infos, chosen, strict=True)})
                if len(found) > CHOICES:
                    break
        self._keep(found)
