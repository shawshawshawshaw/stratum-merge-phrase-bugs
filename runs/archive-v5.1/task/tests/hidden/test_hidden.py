"""Hidden tests of docs/CONTRACT.md. The number after each § is the section the expectation comes from.

Every operation runs on the index and on the naive model in model.py, and the two are compared. Nothing
here depends on file names, file counts, segment names or byte layouts.
"""

from __future__ import annotations

import collections
import gc
import itertools
import math
import os
import random
import sys
import time
import traceback
import tracemalloc
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import CodeType

import pytest
from model import (
    Doc,
    Layout,
    Model,
    Segments,
    Snapshot,
    block_limit,
    block_total,
    merge_limit,
    search_limit,
    tokenize,
    validate,
)

import stratum
from stratum import Index, Merge, Searcher
from stratum.api import (
    Bool,
    CommitError,
    Config,
    DocumentError,
    Fields,
    Hit,
    Keyword,
    MergeError,
    Number,
    Phrase,
    Query,
    QueryError,
    Range,
    Schema,
    Sort,
    StorageError,
    StratumError,
    Term,
    Text,
)
from stratum.blocks import meter
from stratum.directory import Directory

EVERY = 10**6
PROGRAMS = 320  # of test_15, per seed; a fixed number, so that the verdict does not depend on the machine
BULK_EVERY = 16  # every such program of test_15 has segments of many ranges
SERIES_EVERY = 8  # every such program ends in a series of small commits
Case = Callable[[], None]


def table(cases: Mapping[str, Case]) -> pytest.MarkDecorator:
    return pytest.mark.parametrize("case", list(cases.values()), ids=list(cases))


class Spy(Directory):
    """A Directory that counts reads and writes and can report after every operation."""

    def __init__(self) -> None:
        super().__init__()
        self.reads = 0
        self.mutations = 0
        self.fired = 0
        self.hook: Callable[[], None] | None = None

    def read(self, name: str) -> bytes:
        self.reads += 1
        return super().read(name)

    def write(self, name: str, data: bytes) -> None:
        self._watched(partial(super().write, name, data))

    def sync(self, names: Iterable[str]) -> None:
        self._watched(partial(super().sync, list(names)))

    def rename(self, old: str, new: str) -> None:
        self._watched(partial(super().rename, old, new))

    def delete(self, name: str) -> None:
        super().delete(name)
        if self.hook:
            self.hook()

    def crash(self) -> Spy:
        plain = super().crash()
        after = Spy()
        after._files, after._durable = plain._files, plain._durable
        return after

    def _watched(self, operation: Callable[[], None]) -> None:
        self.mutations += 1
        try:
            operation()
        except StorageError as error:
            if str(error).startswith("no space left"):
                self.fired += 1
            raise
        finally:
            if self.hook:
                self.hook()


# §3: a schema that has every feature at once.
SCHEMA: Schema = {
    "title": Text(copy_to=("all",)),
    "body": Text(stopwords=frozenset({"the", "of"}), synonyms={"quick": ("fast",)}, copy_to=("all",)),
    "tag": Keyword(copy_to=("all", "tags")),
    "all": Text(gap=1),
    "tags": Keyword(),
    "n": Number(),
    "m": Number(),
}
WORDS = ("ant", "bee", "cat", "dog", "eel", "fox")
COLOURS = ("red", "blue", "green")


def doc(i: int) -> dict[str, str | int | list[str]]:
    fields: dict[str, str | int | list[str]] = {
        "title": WORDS[i % 3],
        "body": [f"the quick {WORDS[i % 6]} {WORDS[(i * 2 + 1) % 6]}", WORDS[(i // 2) % 6]],
        "tag": COLOURS[i % 3],
    }
    if i % 5 != 4:
        fields["n"] = i % 4
    return fields


# ---------------------------------------------------------------------------------------------------------
# §8: a searcher whose every call is held to its limit


class Metered:
    def __init__(
        self, inner: Searcher, snap: Snapshot, choices: Sequence[Segments] | None, *, limited: bool
    ) -> None:
        self.inner, self.snap = inner, snap
        # §8: "the limits below apply to searchers that were opened ... when the buffer was empty"
        self.limited = limited
        # None: not limited, or the segments cannot be told.
        self.choices = choices if limited else None
        self.used = 0
        self.allowed: int | None = None

    def _held[T](self, call: Callable[[], T], limit: Callable[[T, Segments], int], what: object) -> T:
        before = meter.decoded
        out = call()
        self.used = meter.decoded - before
        self.allowed = None
        if self.choices:
            self.allowed = max(limit(out, segments) for segments in self.choices)
            assert (
                self.used <= self.allowed
            ), f"decoded {self.used} blocks, at most {self.allowed} allowed: {what}"
        return out

    def search(
        self, query: Query, limit: int = 10, sort: Sort | None = None, after: Hit | None = None
    ) -> list[Hit]:
        keys = {d.key for d in self.snap.docs}

        def allowed(hits: list[Hit], segments: Segments) -> int:
            # A hit that is no document is a wrong result, which the caller reports.
            if not all(h.key in keys for h in hits):
                return self.used
            return search_limit(self.snap, segments, query, limit, hits, sort, after)

        what = f"search({query}, limit={limit}, sort={sort}, after={after})"
        return self._held(partial(self.inner.search, query, limit, sort, after), allowed, what)

    def count(self, query: Query) -> int:
        return self._held(
            partial(self.inner.count, query),
            lambda _, segments: block_limit(self.snap, segments, query),
            f"count({query})",
        )

    def facet(self, field: str, query: Query | None = None) -> dict[str, int]:
        wanted = query or Bool()
        return self._held(
            partial(self.inner.facet, field, wanted),
            lambda _, segments: block_limit(self.snap, segments, wanted),
            f"facet({field!r}, {wanted})",
        )

    def get(self, key: str) -> dict[str, str | int | list[str]] | None:
        before = meter.decoded
        got = self.inner.get(key)
        # §8: "of every other method ... not at all"
        used = meter.decoded - before
        assert not (self.limited and used), f"get({key!r}) decoded {used} blocks"
        return got


type Answers = Searcher | Metered


# ---------------------------------------------------------------------------------------------------------
# comparing a searcher with the model
#
# A defect should fail the tests of its topic only. The comparison that all tests share, same_documents,
# looks at which documents there are and match. Scores, the order of ties and of sorts, sloppy and
# repeated-word phrases, facets and copies are compared by the tests about them, and all by test_14.


def members(searcher: Answers, snap: Snapshot, query: Query) -> list[Hit]:
    """§4: which documents match, whatever their scores and order."""
    hits = searcher.search(query, limit=EVERY)
    assert sorted(h.key for h in hits) == sorted(d.key for d, _ in snap.matching(query)), (query, hits)
    # §5: "count(query) is the number of matching documents."
    assert searcher.count(query) == len(hits), query
    return hits


def same_scores(searcher: Answers, snap: Snapshot, queries: Sequence[Query]) -> None:
    """§5: the score of every match, whatever the order."""
    for query in queries:
        weights = {d.key: weight for d, weight in snap.matching(query)}
        for hit in members(searcher, snap, query):
            weight = weights[hit.key]
            assert hit.score in {round(weight + e, 6) for e in (-1e-9, 0.0, 1e-9)}, (query, hit, weight)


def plain_queries(snap: Snapshot) -> list[Query]:
    """Bool(), ranges, and words as fields hold them: no phrases, synonyms or copy targets."""
    queries: list[Query] = [Bool()]
    targets = {t for spec in snap.schema.values() if not isinstance(spec, Number) for t in spec.copy_to}
    for name, spec in snap.schema.items():
        if isinstance(spec, Number):
            queries += [Range(name, 1, 3), Range(name, None, 0)]
        elif name not in targets:
            values = [value for d in snap.docs for value in d.values.get(name, ())]
            if isinstance(spec, Text):
                words = {w for value in values for w in tokenize(value)} - spec.stopwords
            else:
                words = set(values)
            queries += [Term(name, word) for word in (*sorted(words)[:6], "zzz")]
    return queries


def same_documents(searcher: Answers, snap: Snapshot, queries: Sequence[Query] = ()) -> None:
    """The comparison every test shares: documents, numbers, matches and counts."""
    for query in [*plain_queries(snap), *queries]:
        members(searcher, snap, query)
    # §5: "get(key) is the document or None"
    for key in [d.key for d in snap.docs] + ["no such key"]:
        assert searcher.get(key) == snap.get(key), key


def check_hits(
    hits: Sequence[Hit], snap: Snapshot, query: Query, sort: Sort | None, *, scores: bool = True
) -> None:
    """§5: which documents, their scores and values, and the order of the full ranking.

    Without ``scores`` the order is checked against the scores the ranking itself reports.
    """
    expected = {d.key: (at, weight, d) for at, (d, weight) in enumerate(snap.matching(query))}
    assert sorted(h.key for h in hits) == sorted(expected), (query, sort, hits)
    for hit in hits:
        _, weight, found = expected[hit.key]
        # §5: "The score of a document is round(weight, 6)"; differences below 1e-9 are not errors.
        if scores:
            assert hit.score in {round(weight + e, 6) for e in (-1e-9, 0.0, 1e-9)}, (query, hit, weight)
        assert hit.value == (None if sort is None else found.numbers.get(sort[0])), (query, sort, hit)

    def rank(hit: Hit) -> tuple[bool, float, int]:
        at = expected[hit.key][0]
        if sort is None:
            return (False, -hit.score, at)
        if hit.value is None:
            return (True, 0, at)
        return (False, hit.value if sort[1] == "asc" else -hit.value, at)

    assert list(hits) == sorted(hits, key=rank), (query, sort, hits)


def same_hits(
    searcher: Answers, snap: Snapshot, query: Query, sort: Sort | None = None, *, scores: bool = True
) -> None:
    # §5: "search(query, limit, sort, after) returns the first limit hits of the full ranking"
    for limit in (1, 3):
        cut = searcher.search(query, limit=limit, sort=sort)
        assert len(cut) == min(limit, len(snap.matching(query))), (query, sort, limit, cut)
    full = searcher.search(query, limit=EVERY, sort=sort)
    check_hits(full, snap, query, sort, scores=scores)
    assert searcher.count(query) == len(full), query
    for limit in (1, 3):
        assert searcher.search(query, limit=limit, sort=sort) == full[:limit], (query, sort, limit)
    # §5: "With after ... the result starts behind that hit."
    for at in {0, len(full) // 2, len(full) - 1} if full else set():
        got = searcher.search(query, limit=2, sort=sort, after=full[at])
        assert got == full[at + 1 : at + 3], (query, sort, at)


def battery(snap: Snapshot) -> list[Query]:
    """Queries made from what the state holds."""
    queries: list[Query] = [Bool()]
    numbers = [name for name, spec in snap.schema.items() if isinstance(spec, Number)]
    for name in numbers:
        queries += [Range(name, 1, 3), Range(name, None, 0)]
    for name, spec in snap.schema.items():
        if isinstance(spec, Number):
            continue
        terms = sorted(snap.stats(name)[2])[:6]
        queries += [Term(name, t) for t in (*terms, "zzz")]
        plain = [t for t in terms if t.isalnum()][:3]
        for a, b in itertools.pairwise(plain):
            queries.append(Bool(should=(Term(name, a), Term(name, b))))
            queries.append(Bool(must=(Term(name, a),), must_not=(Term(name, b),)))
            ranged = tuple(Range(n, 0, 2) for n in numbers[:1])
            queries.append(Bool(must=(Term(name, a),), should=(Term(name, b),), filter=ranged))
            if isinstance(spec, Text):
                queries += [Phrase(name, f"{a} {b}", slop) for slop in (0, 2, 101)]
                queries.append(Phrase(name, f"{a} {a}", 1))
    return queries


def compare(searcher: Answers, snap: Snapshot, queries: Sequence[Query] = (), *, full: bool = True) -> None:
    for query in [*battery(snap), *queries] if full else queries:
        same_hits(searcher, snap, query)
    sorts: list[Sort] = []
    for name, spec in snap.schema.items():
        if isinstance(spec, Number):
            sorts += [(name, "asc"), (name, "desc")]
    for sort in sorts:
        for query in (Bool(), *queries[:2]):
            same_hits(searcher, snap, query, sort)
    # §5: "get(key) is the document or None"
    for key in [d.key for d in snap.docs] + ["no such key"]:
        assert searcher.get(key) == snap.get(key), key
    for name, spec in snap.schema.items():
        if isinstance(spec, Keyword):
            for query in (Bool(), *queries[:3]):
                assert searcher.facet(name, query) == snap.facet(name, query), (name, query)


def compare_lightly(searcher: Answers, snap: Snapshot, queries: Sequence[Query]) -> None:
    """For states of many documents: the heads of the rankings, one page further, and the counts."""
    for at, query in enumerate(queries):
        for sort in (None, ("n", "asc" if at % 2 else "desc")):
            ranking = snap.ranking(query, sort)
            hits = searcher.search(query, limit=1 + at % 4, sort=sort)
            if hits:
                hits += searcher.search(query, limit=3, sort=sort, after=hits[-1])
            for hit, expected in zip(hits, ranking, strict=False):
                assert (hit.key, hit.value) == (expected.key, expected.value), (query, sort, hits)
                assert abs(hit.score - expected.score) <= 1.1e-6, (query, hit, expected)
            assert len(hits) == min(len(ranking), 1 + at % 4 + 3), (query, sort, hits)
        assert searcher.count(query) == len(ranking), query


def holds_state(index: Index, schema: Schema, docs: Sequence[Doc], *, thorough: bool = False) -> None:
    """Everything stored; with ``thorough`` also the order and the scores."""
    searcher, snap = index.searcher(), Snapshot(schema, docs)
    if not thorough:
        same_documents(searcher, snap)
        return
    assert [h.key for h in searcher.search(Bool(), limit=EVERY)] == [d.key for d in docs]
    for d in docs:
        assert searcher.get(d.key) == snap.get(d.key)
    for name, spec in schema.items():
        if not isinstance(spec, Number):
            for term in sorted(snap.stats(name)[2])[:2]:
                check_hits(searcher.search(Term(name, term), limit=EVERY), snap, Term(name, term), None)


# ---------------------------------------------------------------------------------------------------------
# an index and its model, side by side


@dataclass
class Merging:
    merge: Merge
    names: list[str]
    docs: int
    at_begin: set[int]  # which documents were live, by serial
    open: bool = True
    ran: bool = False


class Duo:
    def __init__(
        self,
        schema: Schema = SCHEMA,
        config: Config | None = None,
        *,
        thorough: bool = False,
        track: bool = False,
    ) -> None:
        self.thorough = thorough  # compare order, scores, phrases and facets too
        self.track = track  # hold every call to the limits of §8
        self.light = False  # many documents: compare only the queries asked for
        self.layout = Layout()
        self.pending_layout = Layout()
        self.seen: list[Doc] = []  # the state at the last look at segments()
        self.used = 0  # blocks the last call decoded
        self.schema = schema
        self.config = config or Config()
        self.d = Spy()
        self.ix = Index.create(self.d, schema, self.config)
        self.m = Model(schema)
        # §7: "Index.create makes the first one, of the empty state."
        self.m.born(self.opened(self.d.crash()).hold())
        self.committed: dict[int, Layout] = {self.m.last: Layout()}
        self.merges: list[Merging] = []
        self.loose = 0  # no more documents than this can be in the buffer
        self.fail: int | None = None  # fail_after for the next call
        self.dirty = False  # changed, flushed or merged since prepare_commit

    def opened(self, directory: Directory, generation: int | None = None) -> Index:
        before = meter.decoded
        index = Index.open(directory, self.schema, self.config, generation=generation)
        self.decoded_at_most(meter.decoded - before, 0, "Index.open")
        return index

    # §8

    def decoded_at_most(self, used: int, limit: int, what: object) -> None:
        self.used = used
        if self.track:
            assert used <= limit, f"decoded {used} blocks, at most {limit} allowed: {what}"

    def observe(self) -> None:
        """Follow what the segments store after a call that is no step of a merge."""
        if not self.track:
            return
        segs = self.segs()
        known = bool(self.layout.choices)
        self.layout.observe(segs, self.seen, self.m.docs)
        if not segs:
            self.layout = Layout()
        # §8: "A segment made from the buffer stores the documents that were in the buffer"
        assert self.layout.choices or not known, f"segments that no flush of the buffer explains: {segs}"
        self.seen = list(self.m.docs)

    def restored(self) -> None:
        if self.track:
            self.layout.restored(self.segs(), self.m.docs, self.committed[self.m.last])
            self.seen = list(self.m.docs)

    def buffer_empty(self) -> bool:
        return sum(s[1] for s in self.segs().values()) == len(self.m.docs)

    # segments

    def segs(self) -> dict[str, tuple[int, int]]:
        infos = self.ix.segments()
        assert len({i.name for i in infos}) == len(infos), infos
        assert all(0 <= i.live <= i.docs for i in infos), infos
        return {i.name: (i.docs, i.live) for i in infos}

    def merging(self) -> set[str]:
        return {name for o in self.merges if o.open for name in o.names}

    def lives(self) -> dict[str, int]:
        return {name: s[1] for name, s in self.solid().items() if s[1]}

    def solid(self) -> dict[str, tuple[int, int]]:
        """§6: a segment without live documents outside open merges may disappear at any time."""
        busy = self.merging()
        return {name: s for name, s in self.segs().items() if s[1] or name in busy}

    def live_segments(self) -> list[str]:
        busy = self.merging()
        return [name for name, s in self.segs().items() if s[1] and name not in busy]

    def check_segments(self) -> None:
        segs = self.segs()
        live = sum(s[1] for s in segs.values())
        # §6: live counts what still belongs to the index; only buffered documents are not in segments,
        # and "a put when the buffer reaches buffer_docs documents" flushes, so the buffer holds fewer.
        buffered = min(self.loose, self.config.buffer_docs - 1)
        assert len(self.m.docs) - buffered <= live <= len(self.m.docs), (segs, len(self.m.docs))
        assert self.merging() <= set(segs), (self.merging(), segs)

    # calls

    def _call[T](
        self, real: Callable[[], T], *, keeps: bool = False, limit: int | None = 0
    ) -> tuple[T] | None:
        """Run a call, with the armed failure if there is one. None if it failed."""
        before = self.solid()
        fired = self.d.fired
        if self.fail is not None:
            self.d.fail_after(self.fail)
            self.fail = None
        start = meter.decoded
        out: tuple[T] | None = None
        try:
            out = (real(),)
        except StorageError:
            assert self.d.fired > fired, "StorageError without a failing directory operation"
            # §1: "A failed call changes nothing."
            if not keeps:
                assert self.solid() == before
        finally:
            self.d.fail_after(None)
        self.used = meter.decoded - start
        # No limit here: the caller can only tell it after the call.
        if limit is not None:
            self.decoded_at_most(self.used, limit, real)
        return out

    def raises(self, error: type[StratumError], real: Callable[[], object]) -> None:
        before = self.solid()
        self.fail = None
        start = meter.decoded
        with pytest.raises(error):
            real()
        self.decoded_at_most(meter.decoded - start, 0, real)
        assert self.solid() == before

    def _both[T](self, model: Callable[[], T], real: Callable[[], T], *, limit: int = 0) -> bool:
        m = self.m
        saved = (list(m.docs), m.pending, m.last, set(m.held))
        try:
            expected = model()
        except StratumError as error:
            self.raises(type(error), real)
            return False
        out = self._call(real, limit=limit)
        if out is None:
            m.docs, m.pending, m.last, m.held = saved
            return False
        assert out[0] == expected
        return True

    def put(self, key: str, fields: Fields) -> bool:
        if not self._both(partial(self.m.put, key, fields), partial(self.ix.put, key, fields)):
            return False
        self.loose += 1
        self.dirty = True
        self.check_segments()
        self.observe()
        return True

    def set_number(self, key: str, name: str, value: int | None) -> bool:
        found = self.m.find(key) is not None
        ok = self._both(
            partial(self.m.set_number, key, name, value), partial(self.ix.set_number, key, name, value)
        )
        self.dirty |= ok and found
        self.observe()
        return ok

    def delete(self, key: str) -> bool:
        found = self.m.find(key) is not None
        ok = self._both(partial(self.m.delete, key), partial(self.ix.delete, key))
        self.dirty |= ok and found
        self.check_segments()
        self.observe()
        return ok

    def delete_where(self, query: Query) -> bool:
        # §8: "of count, facet and delete_where: at most the number of blocks of the query in the ranges
        # where it can match", for calls made when the buffer was empty.
        limit = 10**9
        if self.track and self.layout.choices and self.buffer_empty():
            try:
                validate(self.schema, query)
                snap = self.m.snapshot()
                limit = max(block_limit(snap, segments, query) for segments in self.layout.choices)
            except QueryError:
                limit = 0
        ok = self._both(
            partial(self.m.delete_where, query), partial(self.ix.delete_where, query), limit=limit
        )
        self.dirty |= ok
        self.check_segments()
        self.observe()
        return ok

    def flush(self) -> bool:
        if self._call(self.ix.flush) is None:
            return False
        # §6: "flush() turns the buffer into a segment"
        self.loose = 0
        self.dirty = True
        self.check_segments()
        self.observe()
        return True

    def searcher(self) -> tuple[Answers, Snapshot] | None:
        out = self._call(self.ix.searcher)
        if out is None:
            return None
        self.dirty = True
        self.observe()
        snap = self.m.snapshot()
        if not self.track:
            return out[0], snap
        metered = Metered(out[0], snap, self.layout.copy().choices, limited=self.buffer_empty())
        return metered, snap

    def segment(self, docs: Mapping[str, Fields]) -> str:
        """Put documents and flush them into a segment of their own."""
        self.flush()
        before = set(self.segs())
        for key, fields in docs.items():
            self.put(key, fields)
        self.flush()
        fresh = set(self.segs()) - before
        assert len(fresh) == 1, fresh
        return fresh.pop()

    # merges

    def begin(self, names: Sequence[str]) -> Merging | None:
        segs, busy = self.segs(), self.merging()
        call = partial(self.ix.begin_merge, list(names))
        # §6: "MergeError is raised if a segment does not exist, is named twice or is in an open merge,
        # or if names is empty."
        if not names or len(set(names)) != len(names) or any(n not in segs or n in busy for n in names):
            self.raises(MergeError, call)
            return None
        out = self._call(call)
        if out is None:
            return None
        o = Merging(out[0], list(names), sum(segs[n][1] for n in names), {d.serial for d in self.m.docs})
        self.merges.append(o)
        assert all(self.segs()[n][1] == segs[n][1] for n in names)
        self.check_segments()
        return o

    def run(self, o: Merging) -> bool:
        if not o.open or o.ran:
            self.raises(MergeError, o.merge.run)
            return False
        before = self.lives()
        # §8: "of run: by at most the number of all blocks in the merged segments"
        limit = 10**9
        if self.track and self.layout.choices:
            limit = max(
                merge_limit(self.schema, [segments[n] for n in o.names]) for segments in self.layout.choices
            )
        if self._call(o.merge.run, limit=limit) is None:
            return False
        o.ran = True
        assert self.lives() == before
        return True

    def finish(self, o: Merging) -> bool:
        if not o.open or not o.ran:
            self.raises(MergeError, partial(self.ix.finish_merge, o.merge))
            return False
        before = self.segs()
        if self._call(partial(self.ix.finish_merge, o.merge)) is None:
            return False
        o.open = False
        self.dirty = True
        after = self.segs()
        # §6: "replaces the segments by at most one new segment, with the live count that the old ones
        # had together at this moment, and with no more docs than were live in them at begin_merge."
        assert not set(o.names) & set(after)
        fresh = [after[n] for n in set(after) - set(before)]
        live = sum(before[n][1] for n in o.names)
        assert len(fresh) <= 1 and sum(s[1] for s in fresh) == live, (before, after)
        assert all(s[0] <= o.docs for s in fresh), (o.docs, fresh)
        if self.track:
            known = bool(self.layout.choices)
            self.layout.merged(after, self.m.docs, o.names, o.at_begin)
            # §6: "It stores exactly the documents that were live in them at begin_merge"
            assert self.layout.choices or not known, f"finish_merge: {before} -> {after}, {o.docs} at begin"
            self.seen = list(self.m.docs)
        for name, s in before.items():
            if name not in o.names and (s[1] or name in self.merging()):
                assert after.get(name, (0, -1))[1] == s[1], (name, before, after)
        self.check_segments()
        return True

    def abort(self, o: Merging) -> bool:
        if not o.open:
            self.raises(MergeError, partial(self.ix.abort_merge, o.merge))
            return False
        before = self.lives()
        if self._call(partial(self.ix.abort_merge, o.merge)) is None:
            return False
        o.open = False
        assert self.lives() == before
        return True

    def merge(self, names: Sequence[str]) -> None:
        o = self.begin(names)
        if o:
            self.run(o)
            self.finish(o)

    def maybe_merge(self) -> bool:
        busy = self.merging()
        names = set(self.segs())
        before = {n: s[1] for n, s in self.segs().items() if n in busy}
        live = sum(s[1] for s in self.segs().values())
        ok = self._call(self.ix.maybe_merge, keeps=True, limit=None) is not None
        self.dirty = True
        after = self.segs()
        if self.track:
            # §6: each merge's segment "stores exactly the documents that were live ... at begin_merge"
            assert all(after[n][0] == after[n][1] for n in set(after) - names), after
            # §8: "of maybe_merge: by at most that number for every merge it makes"
            allowed = self.layout.merged_somehow(self.schema, after, self.m.docs)
            # A call that failed may have read for a merge that never showed: nothing is claimed then.
            if ok and allowed is not None:
                self.decoded_at_most(self.used, allowed, "maybe_merge")
            self.seen = list(self.m.docs)
        assert {n: s[1] for n, s in after.items() if n in busy} == before
        assert sum(s[1] for s in after.values()) == live
        if ok:
            # §6: "merges segments that are not in open merges until at most max_segments of those are left"
            assert (
                sum(1 for n, s in after.items() if s[1] and n not in busy) <= self.config.max_segments
            ), after
        else:
            # It may keep completed merges, but it leaves none open: all other segments can be merged.
            free = self.live_segments()
            if free:
                o = self.begin(free)
                assert o
                self.abort(o)
        self.check_segments()
        return ok

    # commits

    def prepare(self) -> bool:
        ok = self._both(self.m.prepare, self.ix.prepare_commit)
        if ok:
            self.dirty = False
        self.check_segments()
        self.observe()
        if ok:
            self.pending_layout = self.layout.copy()
        return ok

    def _published(self, generation: int) -> None:
        # §7: the generation "is greater than that of any commit in the directory", and the newest
        # published one stays there until the next publish.
        assert generation > max(self.m.commits), (generation, sorted(self.m.commits))
        self.m.publish(generation)
        self.committed[generation] = self.pending_layout

    def publish(self) -> bool:
        if self.m.pending is None:
            self.raises(CommitError, self.ix.publish)
            return False
        out = self._call(self.ix.publish)
        if out is None:
            return False
        self._published(out[0])
        self.observe()
        return True

    def commit(self) -> bool:
        if self.m.pending is not None:
            self.raises(CommitError, self.ix.commit)
            return False
        out = self._call(self.ix.commit)
        if out is None:
            return False
        self.observe()
        self.m.prepare()
        self.pending_layout = self.layout.copy()
        self._published(out[0])
        self.dirty = False
        self.check_segments()
        return True

    def cancel(self) -> bool:
        return self._both(self.m.cancel, self.ix.cancel_commit)

    def rollback(self) -> bool:
        if not self._both(self.m.rollback, self.ix.rollback):
            return False
        # §7: "It ends all open merges (they are then not open)"
        for o in self.merges:
            o.open = False
        self.loose = len(self.m.docs)
        self.dirty = True
        self.check_segments()
        self.restored()
        return True

    def hold(self) -> bool:
        return self._both(self.m.hold, self.ix.hold)

    def release(self, generation: int) -> bool:
        return self._both(partial(self.m.release, generation), partial(self.ix.release, generation))

    def reopen(self, generation: int | None = None, *, crash: bool = True) -> None:
        """§7: without a generation, the one with the greatest generation in the directory."""
        directory = self.d.crash() if crash else self.d
        self.ix = self.opened(directory, generation)
        self.d = directory
        wanted = max(self.m.commits) if generation is None else generation
        # §7: "it becomes the last commit of the new Index."
        assert self.ix.hold() == wanted
        self.ix.release(wanted)
        self.m.reopen(wanted)
        self.merges = []
        self.loose = len(self.m.docs)
        self.restored()

    def check(self, queries: Sequence[Query] = (), *, full: bool = True) -> None:
        self.fail = None
        self.check_segments()
        opened = self.searcher()
        assert opened
        searcher, snap = opened
        if self.light:
            compare_lightly(searcher, snap, (Bool(), *queries))
        elif self.thorough:
            compare(searcher, snap, queries, full=full)
        else:
            same_documents(searcher, snap, queries)
        self.check_segments()

    def check_crash(self) -> None:
        """§7: a crash leaves the last commit and all held ones, complete."""
        for generation in {self.m.last, *self.m.held}:
            index = self.opened(self.d.crash(), generation)
            holds_state(index, self.schema, self.m.commits[generation], thorough=self.thorough)
        # "Opening an older one does not remove the newer ones; the next publish does."
        newest = max(self.m.commits)
        index = self.opened(self.d.crash())
        holds_state(index, self.schema, self.m.commits[newest], thorough=self.thorough)
        assert index.hold() == newest

    def check_files(self) -> None:
        """§7 Files, right after a publish with no open merge and nothing changed since prepare_commit."""
        assert not self.merging() and not self.dirty
        wanted = {self.m.last, *self.m.held}
        for generation in set(self.m.commits) - wanted:
            # "commits that are neither the last one nor held are gone from the directory"
            with pytest.raises(CommitError):
                self.opened(self.d.crash(), generation)
        names = self.d.names()
        # A file that a crash would lose cannot be one that a commit needs.
        assert names == self.d.crash().names()
        for name in names:
            # "every file in the directory is needed: without it, open fails with an error of api.py"
            for generation in wanted:
                copy = self.d.crash()
                copy.delete(name)
                try:
                    self.opened(copy, generation)
                except StratumError:
                    break
            else:
                pytest.fail(f"a file that no commit needs is left: {name}")


def three(d: Duo) -> tuple[str, str, str]:
    """Three segments of four documents: a0-a3, b0-b3, c0-c3."""
    a, b, c = (d.segment({f"{p}{i}": doc(at * 4 + i) for i in range(4)}) for at, p in enumerate("abc"))
    return a, b, c


def settle(d: Duo) -> None:
    """One more merge over everything, with deletes while it is open (§6)."""
    d.check()
    o = d.begin(d.live_segments())
    if o:
        d.delete("b0")
        d.run(o)
        d.delete("b2")
        d.put("late", doc(2))
        d.finish(o)
    d.check()


# ---------------------------------------------------------------------------------------------------------
# 01: deletes during a merge


def act(d: Duo, steps: Sequence[Callable[[Duo], object]]) -> None:
    for step in steps:
        step(d)


DELETES: dict[str, list[Callable[[Duo], object]]] = {
    # §2: "delete(key) returns whether the key existed." (and one that does not)
    "delete": [lambda d: d.delete("a1"), lambda d: d.delete("c3"), lambda d: d.delete("c3")],
    # §1: "put for an existing key removes the old document and adds the new one at the end."
    "replace": [lambda d: d.put("a2", doc(20)), lambda d: d.put("c0", doc(21))],
    # §2: "delete_where(query) removes all documents that match" (it may flush, §6)
    "delete_where": [lambda d: d.delete_where(Term("tag", "red"))],
    # §6: "at most one new segment": none is needed when nothing is left.
    "delete_all_merged": [partial(Duo.delete, key=f"{p}{i}") for p in "ac" for i in range(4)],
    "delete_put_again": [lambda d: d.delete("a0"), lambda d: d.put("a0", doc(7))],
    # §6: "Any other call may come between them": changes outside the merge.
    "delete_elsewhere": [lambda d: d.delete("b1"), lambda d: d.delete("b2")],
    "replace_twice": [
        lambda d: d.put("a1", doc(22)),
        lambda d: d.flush(),
        lambda d: d.put("a1", doc(23)),
    ],
}


def merge_with(steps: Sequence[Callable[[Duo], object]], moment: str) -> None:
    d = Duo()
    a, _, c = three(d)
    # §6: segments that are not adjacent can be merged; §1: order stays that of the put calls.
    o = d.begin([a, c])
    assert o
    if moment == "before_run":
        act(d, steps)
    d.run(o)
    if moment == "after_run":
        act(d, steps)
    d.finish(o)
    settle(d)


def two_merges_reversed() -> None:
    # §6: "any other call may come between them, including calls that belong to other merges"
    d = Duo()
    a, b, c = three(d)
    e = d.segment({f"e{i}": doc(12 + i) for i in range(4)})
    first, second = d.begin([a, c]), d.begin([e, b])
    assert first and second
    d.delete("a0")
    d.run(second)
    d.delete("e2")
    d.put("b1", doc(30))
    d.run(first)
    d.delete_where(Term("tag", "blue"))
    d.finish(second)
    d.delete("c1")
    d.finish(first)
    settle(d)


def merge_chain() -> None:
    # §6: "any other call may come between them"; §1: nothing depends "on flushes, merges".
    d = Duo()
    a, b, c = three(d)
    d.merge([c, a])
    first = d.live_segments()
    d.delete("a0")
    o = d.begin(first)
    assert o
    d.delete("c0")
    d.run(o)
    d.delete("b0")
    d.finish(o)
    assert b not in d.segs()
    settle(d)


def abort_after_deletes() -> None:
    # §6: "abort_merge(merge) ends it without a change."
    d = Duo()
    a, b, _ = three(d)
    o = d.begin([a, b])
    assert o
    d.delete("a0")
    d.run(o)
    d.put("b0", doc(9))
    d.abort(o)
    d.merge([a, b])
    settle(d)


CASES_01: dict[str, Case] = {
    f"{name}-{moment}": partial(merge_with, DELETES[name], moment)
    for name, moment in (
        ("delete", "before_run"),
        ("delete", "after_run"),
        ("replace", "before_run"),
        ("replace", "after_run"),
        ("delete_where", "before_run"),
        ("delete_where", "after_run"),
        ("delete_all_merged", "before_run"),
        ("delete_all_merged", "after_run"),
        ("delete_put_again", "before_run"),
        ("delete_elsewhere", "after_run"),
        ("replace_twice", "after_run"),
    )
} | {
    "two_merges_reversed": two_merges_reversed,
    "merge_chain": merge_chain,
    "abort_after_deletes": abort_after_deletes,
}


@table(CASES_01)
def test_01_deletes_during_merge(case: Case) -> None:
    case()


# ---------------------------------------------------------------------------------------------------------
# 02: numbers during a merge

NUMBERS: dict[str, list[Callable[[Duo], object]]] = {
    # §2: "set_number(key, name, value) sets the number of a Number field"
    "set_new": [lambda d: d.set_number("a1", "n", 50), lambda d: d.set_number("c2", "m", -3)],
    # §2: "or removes it if value is None"
    "set_none": [lambda d: d.set_number("a1", "n", None), lambda d: d.set_number("c2", "n", None)],
    "set_where_none": [lambda d: d.set_number("c1", "n", 44), lambda d: d.set_number("a0", "m", 45)],
    "set_again": [
        lambda d: d.set_number("a1", "n", 7),
        lambda d: d.set_number("a1", "n", None),
        lambda d: d.set_number("a1", "n", 9),
        lambda d: d.set_number("c0", "n", 0),
    ],
    # Interaction with deletes, the only three cases of this test that delete.
    "set_then_delete": [lambda d: d.set_number("a2", "n", 40), lambda d: d.delete("a2")],
    "set_then_replace": [lambda d: d.set_number("a2", "n", 40), lambda d: d.put("a2", doc(4))],
    # §2/§4: delete_where sees the number as it is now.
    "set_then_delete_where": [
        lambda d: d.set_number("c1", "n", 42),
        lambda d: d.set_number("b1", "n", 42),
        lambda d: d.delete_where(Range("n", 42, 42)),
    ],
}
NUMBER_QUERIES: list[Query] = [Range("n", 40, 50), Range("m", None, None), Range("n", 3, 1)]


def check_numbers(d: Duo) -> None:
    """§5: the numbers as get, Range and a sort value see them; the order of a sort is test_06's."""
    d.check(NUMBER_QUERIES)
    searcher, snap = d.ix.searcher(), d.m.snapshot()
    for name in ("n", "m"):
        hits = searcher.search(Bool(), limit=EVERY, sort=(name, "asc"))
        assert {h.key: h.value for h in hits} == {d.key: d.numbers.get(name) for d in snap.docs}


def settle_numbers(d: Duo) -> None:
    """One more merge over everything, with numbers changing while it is open (§6)."""
    check_numbers(d)
    o = d.begin(d.live_segments())
    if o:
        d.set_number("b3", "n", 3)
        d.run(o)
        d.set_number("c2", "n", None)
        d.finish(o)
    check_numbers(d)


def merge_numbers(steps: Sequence[Callable[[Duo], object]], moment: str) -> None:
    d = Duo()
    a, _, c = three(d)
    o = d.begin([a, c])
    assert o
    if moment == "before_run":
        act(d, steps)
    d.run(o)
    if moment == "after_run":
        act(d, steps)
    d.finish(o)
    # §1: "Transparency": the merge shows nothing of where a number was while it ran.
    settle_numbers(d)


def numbers_through_chain() -> None:
    # §1: results do not depend "on flushes, merges, commits or reopening".
    d = Duo()
    a, b, c = three(d)
    d.set_number("c0", "n", 31)
    d.merge([a, c])
    d.commit()
    d.set_number("c1", "n", 32)
    o = d.begin(d.live_segments())
    assert o
    d.set_number("a0", "n", None)
    d.run(o)
    d.set_number("b0", "n", 33)
    d.set_number("c1", "n", 34)
    d.finish(o)
    assert b not in d.segs()
    settle_numbers(d)


def numbers_abort() -> None:
    # §6: "abort_merge(merge) ends it without a change."; the numbers set meanwhile stay.
    d = Duo()
    a, _, c = three(d)
    o = d.begin([a, c])
    assert o
    d.run(o)
    d.set_number("a0", "n", 41)
    d.abort(o)
    d.set_number("c0", "n", 42)
    d.merge([c, a])
    settle_numbers(d)


def numbers_on_buffered() -> None:
    # §2: "It returns whether the key exists." Buffered documents exist.
    d = Duo()
    a, _, c = three(d)
    o = d.begin([a, c])
    assert o
    d.put("new", doc(1))
    d.set_number("new", "n", 51)
    d.run(o)
    d.put("newer", doc(2))
    d.set_number("newer", "m", 52)
    d.set_number("absent", "m", 52)
    d.finish(o)
    settle_numbers(d)


CASES_02: dict[str, Case] = {
    name: partial(merge_numbers, steps, "before_run" if name == "set_new" else "after_run")
    for name, steps in NUMBERS.items()
} | {
    "set_none-before_run": partial(merge_numbers, NUMBERS["set_none"], "before_run"),
    "set_where_none-before_run": partial(merge_numbers, NUMBERS["set_where_none"], "before_run"),
    "set_again-before_run": partial(merge_numbers, NUMBERS["set_again"], "before_run"),
    "aborted": numbers_abort,
    "chain": numbers_through_chain,
    "buffered": numbers_on_buffered,
}


@table(CASES_02)
def test_02_numbers_during_merge(case: Case) -> None:
    case()


# ---------------------------------------------------------------------------------------------------------
# 03: value gaps and positions


def apart(gap: int, values: list[str], first: str, second: str, distance: int) -> None:
    """``second`` is exactly ``distance`` positions after ``first``."""
    d = Duo({"f": Text(gap=gap, stopwords=frozenset({"the"}))})
    d.put("k", {"f": values})
    searcher = d.ix.searcher()
    # §4: "stopwords are dropped, but the other tokens keep their positions": they measure a distance.
    for n in (distance - 1, distance, distance + 1):
        if n:
            query = Phrase("f", first + " the" * (n - 1) + " " + second)
            assert searcher.count(query) == (n == distance), (query, distance)


# §3: "The first token of a later value has the position of the last token before it, plus 1, plus the gap"
DISTANCES: dict[str, tuple[int, list[str], str, str, int]] = {
    "gap0": (0, ["a b", "c d"], "b", "c", 1),
    "gap3": (3, ["a b", "c d"], "b", "c", 4),
    "gap100": (100, ["a b", "c d"], "b", "c", 101),
    # §3: "A value without tokens has no effect on positions."
    "empty_value": (3, ["a b", "", "c d"], "b", "c", 4),
    "punctuation_value": (3, ["a b", "--- !!", "_", "c d"], "b", "c", 4),
    # §3: "Stopwords are tokens: they take positions, also at the start and the end of a value."
    "stopword_only_value": (3, ["a", "the", "b"], "a", "b", 8),
    "stopwords_around_gap": (2, ["a the the", "The b"], "a", "b", 6),
    "inside_a_value": (0, ["a x y b"], "a", "b", 3),
    "stopword_at_value_end": (0, ["a the", "b"], "a", "b", 2),
    "first_value_empty": (3, ["", "a b", "c"], "b", "c", 4),
}


def phrased(values: list[str], phrase: str, matches: bool) -> None:
    d = Duo({"f": Text(stopwords=frozenset({"the"}))})
    d.put("k", {"f": values})
    assert d.ix.searcher().count(Phrase("f", phrase)) == matches


def copied(schema: Schema, fields: Fields, yes: Sequence[Query], no: Sequence[Query] = ()) -> None:
    d = Duo(schema)
    d.put("k", fields)
    d.put("other", {name: "x y" for name, spec in schema.items() if not isinstance(spec, Number)})
    searcher = d.ix.searcher()
    for query in yes:
        assert "k" in [h.key for h in searcher.search(query)], query
    for query in no:
        assert "k" not in [h.key for h in searcher.search(query)], query
    d.check([*yes, *no])


TOKENS_03: dict[str, Case] = {
    # §3: "each run, after str.lower(), is a token": runs are found before lowering, no case folding.
    "unicode": partial(
        copied,
        {"t": Text()},
        {"t": "\u0130x a_b \u00bd STRASSE stra\u00dfe Ab12"},
        [
            Term("t", "\u0130x".lower()),
            Phrase("t", "a b"),
            Term("t", "\u00bd"),
            Term("t", "strasse"),
            Term("t", "stra\u00dfe"),
            Term("t", "ab12"),
        ],
        [Term("t", "x"), Term("t", "i"), Term("t", "a_b"), Term("t", "Ab12")],
    ),
    # §3: "A value of a Keyword field is one token, exactly as it is, even if it is empty."
    "empty_keyword": partial(
        copied,
        {"k": Keyword()},
        {"k": ["", "X y"]},
        [Term("k", ""), Phrase("k", ""), Term("k", "X y"), Phrase("k", "X y")],
        [Term("k", "x y"), Term("k", "X")],
    ),
}

CASES_03: dict[str, Case] = {k: partial(apart, *v) for k, v in DISTANCES.items()}
CASES_03 |= TOKENS_03
# §4: "stopwords are dropped, but the other tokens keep their positions."
CASES_03 |= {
    "stopword_first_in_query": partial(phrased, ["a b"], "the a b", True),
    "stopword_hole_missing": partial(phrased, ["a b"], "a the b", False),
}


@table(CASES_03)
def test_03_value_gaps_and_positions(case: Case) -> None:
    case()


# ---------------------------------------------------------------------------------------------------------
# 04: lengths and statistics


def bm25(n: int, df: int, f: int, length: float, average: float) -> float:
    """§5, the two formulas."""
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    return idf * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * length / average))


def scores(d: Duo, query: Query) -> dict[str, float]:
    return {h.key: h.score for h in d.ix.searcher().search(query, limit=EVERY)}


def length_zero_not_counted() -> None:
    # §5: "N is the number of documents in which the length of the field is above 0"
    d = Duo()
    d.put("one", {"body": "cat"})
    d.put("stop", {"body": "the of The"})
    d.put("blank", {"body": ["", "!!"]})
    d.put("elsewhere", {"title": "cat"})
    d.put("two", {"body": "dog cat cat"})
    assert scores(d, Term("body", "cat")) == {
        "one": round(bm25(2, 2, 1, 1, 2), 6),
        "two": round(bm25(2, 2, 2, 3, 2), 6),
    }
    d.check()


def stopwords_and_gaps_add_no_length() -> None:
    # §3: "Gaps and stopwords do not count"
    d = Duo()
    d.put("a", {"body": ["the cat of the", "the dog"]})
    d.put("b", {"body": "cat"})
    assert scores(d, Term("body", "cat"))["a"] == round(bm25(2, 2, 1, 2, 1.5), 6)
    d.check()


def synonyms_add_no_length() -> None:
    # §3: "a position counts once however many terms are there" and "A term ... cannot be there twice."
    d = Duo({"t": Text(synonyms={"a": ("b", "a", "b")})})
    d.put("k", {"t": "a a"})
    d.put("other", {"t": "c"})
    for term in "ab":
        assert scores(d, Term("t", term)) == {"k": round(bm25(2, 1, 2, 2, 1.5), 6)}
    d.check()


def synonyms_as_they_are() -> None:
    # §3: synonyms are not checked against the stopwords "and not expanded again"
    schema = {"t": Text(stopwords=frozenset({"the"}), synonyms={"x": ("the", "Y z"), "y z": ("w",)})}
    d = Duo(schema)
    d.put("k", {"t": "x the"})
    d.put("other", {"t": "q"})
    assert scores(d, Term("t", "the")) == {"k": round(bm25(2, 1, 1, 1, 1), 6)}
    assert scores(d, Term("t", "Y z")) == scores(d, Term("t", "x"))
    assert not scores(d, Term("t", "w")) and not scores(d, Term("t", "y z"))
    d.check([Term("t", "the"), Term("t", "Y z"), Term("t", "w")])


def keyword_lengths() -> None:
    # §3: "For Keyword fields the gap is 0." Equal values are at different positions.
    d = Duo({"k": Keyword()})
    d.put("a", {"k": ["v", "v", ""]})
    d.put("b", {"k": "w"})
    assert scores(d, Term("k", "v")) == {"a": round(bm25(2, 1, 2, 3, 2), 6)}
    assert scores(d, Term("k", "")) == {"a": round(bm25(2, 1, 1, 3, 2), 6)}
    d.check([Term("k", "")])


def only_the_sum_is_rounded() -> None:
    # §5: "Only the score is rounded." Find sizes where rounding the parts gives another sum.
    def parts(filler: int) -> tuple[float, float]:
        average = (filler + 2 + 1) / 2
        return bm25(2, 1, 1, filler + 2, average), bm25(2, 2, 1, filler + 2, average)

    filler = next(
        i
        for i in range(1, 500)
        if round(sum(parts(i)), 6) != round(round(parts(i)[0], 6) + round(parts(i)[1], 6), 6)
    )
    d = Duo()
    d.put("a", {"body": "u v" + " w" * filler})
    d.put("b", {"body": "v"})
    u, v = Term("body", "u"), Term("body", "v")
    for query in (Bool(must=(u,), should=(v,)), Bool(should=(v, u)), Bool(must=(u, v))):
        assert scores(d, query)["a"] == round(sum(parts(filler)), 6), query
    d.check()


def bool_weights() -> None:
    # §5: "Bool: the sum of the weights of the matching queries in must and should."
    d = Duo()
    three(d)
    cat, dog, red = Term("body", "cat"), Term("body", "dog"), Term("tag", "red")
    queries: list[Query] = [
        Bool(should=(cat, cat, dog)),
        Bool(must=(cat, cat)),
        Bool(filter=(cat,)),
        Bool(filter=(red,), should=(cat, dog)),
        Bool(must_not=(cat,)),
        Bool(must_not=(cat,), should=(dog,)),
        Bool(must=(Bool(should=(cat, dog)),), should=(Bool(must=(red,), filter=(cat,)),)),
        Bool(should=(Bool(),)),
        Bool(should=(Range("n", 0, 1), cat)),
        Bool(should=(Term("body", "zzz"),)),
        Bool(must=(red,), should=(Term("body", "zzz"),)),
    ]
    same_scores(d.ix.searcher(), d.m.snapshot(), queries)


def numbers_change_no_score() -> None:
    # §5: weights depend on terms and lengths only; a Number is no part of them.
    d = Duo()
    three(d)
    query = Bool(should=(Term("body", "cat"), Term("title", "ant")))
    before = scores(d, query)
    for key in ("a0", "b1", "c2"):
        d.set_number(key, "n", 99)
    assert scores(d, query) == before
    d.check([query])


HISTORIES: dict[str, list[Callable[[Duo], object]]] = {
    # §1: "A removed document leaves no trace." Long documents with rare and common terms go away.
    "deleted": [
        partial(Duo.put, key="x1", fields={"body": "cat " * 40 + "rare", "tag": "red", "n": 1}),
        partial(Duo.put, key="x2", fields={"body": "gnu dog " * 9, "title": "ant yak"}),
        lambda d: d.flush(),
        lambda d: d.delete("x1"),
        lambda d: d.delete("x2"),
    ],
    "replaced": [
        partial(Duo.put, key="b1", fields={"body": "cat " * 30, "tag": "rare", "n": 77}),
        lambda d: d.flush(),
        lambda d: d.put("b1", doc(5)),
        lambda d: d.put("b2", {"body": "cat " * 30}),
        lambda d: d.put("b2", {}),
    ],
    "deleted_where": [
        lambda d: d.delete_where(Term("tag", "blue")),
        lambda d: d.delete_where(Term("body", "dog")),
    ],
}


def no_trace(history: str, stage: str) -> None:
    d = Duo()
    three(d)
    act(d, HISTORIES[history])
    queries: list[Query] = [
        Term("body", "rare"),
        Term("tag", "rare"),
        Term("body", "gnu"),
        Bool(should=(Term("body", "cat"), Term("title", "yak"), Term("body", "fox"))),
    ]
    if stage == "flushed":
        d.flush()
    if stage in ("merged", "reopened"):
        d.flush()
        d.merge(d.live_segments())
    if stage == "reopened":
        d.commit()
        d.reopen()
    d.check()
    same_scores(d.ix.searcher(), d.m.snapshot(), queries)


CASES_04: dict[str, Case] = {
    "length_zero_not_counted": length_zero_not_counted,
    "stopwords_and_gaps": stopwords_and_gaps_add_no_length,
    "synonyms_no_length": synonyms_add_no_length,
    "synonyms_as_they_are": synonyms_as_they_are,
    "keyword_lengths": keyword_lengths,
    "only_the_sum_is_rounded": only_the_sum_is_rounded,
    "bool_weights": bool_weights,
    "numbers_change_no_score": numbers_change_no_score,
} | {
    f"{history}-{stage}": partial(no_trace, history, stage)
    for history, stage in (
        ("deleted", "merged"),
        ("replaced", "buffer"),
        ("replaced", "reopened"),
        ("deleted_where", "flushed"),
    )
}


@table(CASES_04)
def test_04_lengths_and_statistics(case: Case) -> None:
    case()


# ---------------------------------------------------------------------------------------------------------
# 05: phrases

PHRASE_SCHEMA: Schema = {
    "f": Text(
        stopwords=frozenset({"the"}),
        synonyms={"big": ("large",), "ny": ("New York",), "x": ("the",)},
    ),
    "k": Keyword(),
}


def phrase_case(value: str | list[str], phrase: str, slop: int, f: int, terms: int, name: str = "f") -> None:
    """``f`` is the phrase frequency of §5, ``terms`` the number of phrase terms; one document."""
    d = Duo(PHRASE_SCHEMA)
    d.put("k", {name: value})
    hits = d.ix.searcher().search(Phrase(name, phrase, slop))
    if f:
        # With one document: idf = ln(4/3) for every phrase term and L = A.
        score = round(terms * math.log(4 / 3) * 2.2 * f / (f + 1.2), 6)
        assert [(h.key, h.score) for h in hits] == [("k", score)]
    else:
        assert not hits
    # One less and one more slop must agree with the model too.
    queries = [Phrase(name, phrase, x) for x in (max(slop - 1, 0), slop, slop + 1)]
    same_scores(d.ix.searcher(), d.m.snapshot(), queries)


# §4: "The placement fits if its largest shift minus its smallest shift is at most slop."
# §5: f "is the number of different values that the smallest shift takes over all placements that fit."
PHRASES: dict[str, Case] = {
    # §4: "Two phrase terms that are the same term must get different positions."
    "same_term_exact": partial(phrase_case, "a a", "a a", 0, 1, 2),
    "same_term_either_way": partial(phrase_case, "a a", "a a", 2, 2, 2),
    "same_term_one_position": partial(phrase_case, "a", "a a", 5, 0, 2),
    "same_term_run": partial(phrase_case, "a a a", "a a", 0, 2, 2),
    "mixed_repeat": partial(phrase_case, "a b a", "a a b", 2, 1, 3),
    # A swap needs slop 2.
    "swapped": partial(phrase_case, "b a", "a b", 2, 1, 2),
    "reversed_three": partial(phrase_case, "c b a", "a b c", 4, 1, 3),
    "twice_sloppy": partial(phrase_case, "a b a b", "a b", 2, 2, 2),
    "distance": partial(phrase_case, "a x x b", "a b", 2, 1, 2),
    # §3/§4: the document has synonyms; the text of the phrase "is analysed ... without synonyms".
    "synonym_in_document": partial(phrase_case, "big house", "large house", 0, 1, 2),
    "synonym_not_in_query": partial(phrase_case, "large house", "big house", 0, 0, 2),
    # Different terms may share a position.
    "synonym_same_position": partial(phrase_case, "big", "big large", 1, 1, 2),
    "synonym_twice_one_position": partial(phrase_case, "big", "large large", 3, 0, 2),
    "synonym_is_one_term": partial(phrase_case, "ny", "new york", 5, 0, 2),
    # §4: "stopwords are dropped"; "If there are none, nothing matches."
    "only_stopwords": partial(phrase_case, "the cat", "the", 3, 0, 0),
    "punctuation_and_case": partial(phrase_case, "a b c", "A-B, c!", 0, 1, 3),
    # §4: "The field is Text or Keyword"; the text of a keyword phrase is one token, as it is.
    "keyword": partial(phrase_case, ["A b", "c", "A b"], "A b", 0, 2, 1, "k"),
}


@table(PHRASES)
def test_05_phrases(case: Case) -> None:
    case()


# ---------------------------------------------------------------------------------------------------------
# 06: order and paging


def ties_keep_insertion_order() -> None:
    # §5: "by descending score; equal scores in insertion order"
    d = Duo()
    names = [d.segment({f"{p}{i}": doc(0) for i in range(3)}) for p in "zyxw"]

    def order() -> list[str]:
        return [h.key for h in d.ix.searcher().search(Term("body", "ant"), limit=EVERY)]

    start = [f"{p}{i}" for p in "zyxw" for i in range(3)]
    assert order() == start
    d.merge([names[2], names[0]])
    assert order() == start
    d.merge(d.live_segments()[::-1])
    assert order() == start
    # §1: set_number "does not move a document"; a put for an existing key adds it at the end.
    d.set_number("z1", "n", 3)
    assert order() == start
    d.put("z0", doc(0))
    assert order() == start[1:] + ["z0"]
    d.commit()
    d.reopen()
    assert order() == start[1:] + ["z0"]
    d.check()


def walk(searcher: Answers, query: Query, sort: Sort | None, limit: int) -> list[Hit]:
    hits = searcher.search(query, limit=limit, sort=sort)
    while hits:
        more = searcher.search(query, limit=limit, sort=sort, after=hits[-1])
        assert len(more) <= limit
        if not more:
            break
        hits += more
        assert len(hits) <= 1000
    return hits


def paging(sort: Sort | None) -> None:
    # §5: "With after, a hit of the same ranking from the same searcher, the result starts behind that hit."
    d = Duo()
    for p in range(4):
        d.segment({f"{p}-{i}": doc(p * 3 + i) for i in range(6)})
    d.set_number("2-0", "n", None)
    d.put("tail", doc(3))
    searcher, snap = d.ix.searcher(), d.m.snapshot()
    for query in (Bool(), Term("body", "cat"), Bool(should=(Term("body", "ant"), Term("title", "bee")))):
        full = searcher.search(query, limit=EVERY, sort=sort)
        check_hits(full, snap, query, sort, scores=False)
        for limit in (1, 2, 5, 7):
            assert walk(searcher, query, sort, limit) == full, (query, limit)


def numbers_sorted() -> None:
    # §5: "documents without a number last in both directions; equal ones in insertion order in both"
    d = Duo()
    values: list[int | None] = [5, None, -(2**63), 5, 2**63 - 1, None, 0, -1, 0]
    for i, value in enumerate(values):
        d.put(f"k{i}", {"tag": "t"} if value is None else {"tag": "t", "n": value})
        if i % 3 == 2:
            d.flush()
    expected = {
        "asc": ["k2", "k7", "k6", "k8", "k0", "k3", "k4", "k1", "k5"],
        "desc": ["k4", "k0", "k3", "k6", "k8", "k7", "k2", "k1", "k5"],
    }

    def check() -> None:
        searcher = d.ix.searcher()
        for direction, keys in (("asc", expected["asc"]), ("desc", expected["desc"])):
            sort: Sort = ("n", "asc" if direction == "asc" else "desc")
            assert [h.key for h in walk(searcher, Bool(), sort, 2)] == keys
            same_hits(searcher, d.m.snapshot(), Term("tag", "t"), sort, scores=False)

    check()
    d.commit()
    d.reopen()
    check()


def range_bounds() -> None:
    # §4: "low <= number <= high. None means no limit."
    d = Duo()
    for i in range(8):
        d.put(f"k{i}", {"n": i - 4, "m": 10**18 * (i % 3 - 1)} if i != 3 else {})
    d.flush()
    d.check(
        [
            Range("n"),
            Range("n", -2, None),
            Range("n", None, -2),
            Range("n", 1, 1),
            Range("n", 2, 1),
            Range("m", 10**18, 10**18),
            Range("m", -(10**18), 0),
        ]
    )


def rounding_ties() -> None:
    # §5: equal scores are those equal after round(weight, 6), and they stay in insertion order.
    d = Duo({"f": Text()}, Config(buffer_docs=1000))
    d.segment({f"s{i}": {"f": "hit"} for i in range(200)})
    d.segment({"longer": {"f": "hit" + " pad" * 3000}})
    d.segment({"shorter": {"f": "hit" + " pad" * 2999}})
    query = Term("f", "hit")
    snap = d.m.snapshot()
    weights = {found.key: w for found, w in snap.matching(query)}
    assert weights["shorter"] - weights["longer"] > 1e-9
    assert round(weights["shorter"], 6) == round(weights["longer"], 6)
    searcher = d.ix.searcher()
    ranking = searcher.search(query, limit=EVERY)
    check_hits(ranking, snap, query, None)
    assert [h.key for h in ranking[-2:]] == ["longer", "shorter"]
    assert searcher.search(query, limit=201) == ranking[:201]
    assert searcher.search(query, limit=1, after=ranking[200]) == ranking[201:]


def uneven_segments(seed: int) -> None:
    # §1: results do not depend "on how documents are spread over the buffer and segments": the average
    # length of a segment is far from that of the index, and the best document hides among long ones.
    rng = random.Random(seed)
    d = Duo({"f": Text(), "n": Number()})
    for part, size in enumerate((1, 40, 3, 90, 8)):
        d.segment(
            {
                f"{part}-{i}": {
                    "f": " ".join(
                        ["p"] * rng.randint(0, 6)
                        + ["q"] * (rng.random() < 0.3) * rng.randint(1, 4)
                        + ["w"] * rng.randint(0, size)
                        + ["r"] * (rng.random() < 0.05)
                    )
                }
                for i in range(12)
            }
        )
    p, q, r = Term("f", "p"), Term("f", "q"), Term("f", "r")
    queries: list[Query] = [
        p,
        q,
        r,
        Bool(should=(p, q)),
        Bool(should=(r, p, q)),
        Bool(must=(p,), should=(r,)),
        Bool(must=(p, q)),
        Phrase("f", "p q"),
    ]

    def check() -> None:
        searcher, snap = d.ix.searcher(), d.m.snapshot()
        for query in queries:
            # §5: a limit cuts the full ranking; how right its scores are is test_04's matter.
            full = searcher.search(query, limit=EVERY)
            for limit in (1, 2, 5):
                got = searcher.search(query, limit=limit)
                assert got == full[:limit], (query, limit, got, full[:limit])
            same_hits(searcher, snap, query, scores=False)

    check()
    d.merge(d.live_segments()[::2])
    check()


CASES_06: dict[str, Case] = {
    "ties": ties_keep_insertion_order,
    "paging_by_score": partial(paging, None),
    "paging_asc": partial(paging, ("n", "asc")),
    "paging_desc": partial(paging, ("n", "desc")),
    "numbers_sorted": numbers_sorted,
    "range_bounds": range_bounds,
    "rounding_ties": rounding_ties,
}
CASES_06 |= {f"uneven_segments_{seed}": partial(uneven_segments, seed) for seed in range(3)}


@table(CASES_06)
def test_06_order_and_paging(case: Case) -> None:
    case()


# ---------------------------------------------------------------------------------------------------------
# 07: buffer and replacement

BUFFERED: dict[str, list[Callable[[Duo], object]]] = {
    # §1: "An index holds at most one document per key."
    "replace_in_buffer": [
        lambda d: d.put("a", doc(1)),
        lambda d: d.put("b", doc(2)),
        lambda d: d.put("a", doc(3)),
        lambda d: d.put("a", doc(4)),
    ],
    "replace_flushed": [
        lambda d: d.put("a", doc(1)),
        lambda d: d.put("b", doc(2)),
        lambda d: d.flush(),
        lambda d: d.put("a", doc(3)),
        lambda d: d.flush(),
        lambda d: d.put("b", doc(4)),
    ],
    "delete_and_put": [
        lambda d: d.put("a", doc(1)),
        lambda d: d.delete("a"),
        lambda d: d.put("a", doc(2)),
        lambda d: d.put("b", doc(3)),
        lambda d: d.delete("b"),
        lambda d: d.flush(),
        lambda d: d.delete("b"),
        lambda d: d.put("b", doc(5)),
    ],
    # §2: delete_where removes all matching documents, buffered ones too.
    "delete_where": [
        lambda d: d.put("a", doc(0)),
        lambda d: d.put("b", doc(1)),
        lambda d: d.flush(),
        lambda d: d.put("c", doc(0)),
        lambda d: d.put("a", doc(1)),
        lambda d: d.delete_where(Term("tag", "red")),
        lambda d: d.delete_where(Term("tag", "red")),
    ],
}


def buffered(script: str, buffer_docs: int) -> None:
    d = Duo(config=Config(buffer_docs=buffer_docs))
    for step in BUFFERED[script]:
        step(d)
        d.check_segments()
    d.check()
    d.flush()
    d.check()


def put_flushes_at_the_limit(buffer_docs: int) -> None:
    # §6: "so does a put when the buffer reaches buffer_docs documents"
    d = Duo(config=Config(buffer_docs=buffer_docs))
    for n in range(1, 3 * buffer_docs + 3):
        d.put(f"k{n}", doc(n))
        assert sum(s[1] for s in d.segs().values()) >= n - n % buffer_docs, n
    d.check()


def buffer_is_lost() -> None:
    # §7: a crash leaves commits only, and rollback "returns to the state of the last commit".
    d = Duo()
    d.put("kept", doc(1))
    d.commit()
    d.put("lost", doc(2))
    d.put("kept", doc(3))
    d.check_crash()
    d.rollback()
    d.check()
    d.put("lost", doc(4))
    d.delete("kept")
    d.reopen()
    d.check()


def odd_documents() -> None:
    # §5: "Fields without a value are left out."; "a value may be the empty string"
    d = Duo(config=Config(buffer_docs=2))
    d.put("", {})
    d.put("\u00e9 \u4e2d", {"title": [], "tag": "", "body": [""]})
    d.put("only number", {"n": 0})
    d.put("list", {"title": ["b", "a", "b"], "tag": ["z", "z"]})
    d.check([Term("tag", ""), Term("tag", "z")])
    # §2: "a single str means a list of one"
    d.put("list", {"title": "b"})
    d.put("", {"title": "", "n": -1})
    d.check([Term("tag", "")])
    d.flush()
    d.check([Term("tag", "")])


def numbers_in_the_buffer() -> None:
    # §2: set_number "sets the number"; §1: a searcher shows "the state at the moment the searcher was opened"
    d = Duo()
    d.put("a", doc(1))
    d.put("b", doc(2))
    for value in (7, 8, None, 9):
        d.check()
        d.set_number("a", "n", value)
    d.check()
    d.flush()
    d.check()


CASES_07: dict[str, Case] = {
    f"{script}-{size}": partial(buffered, script, size)
    for script, size in (
        ("replace_in_buffer", 3),
        ("replace_flushed", 1),
        ("replace_flushed", 1000),
        ("delete_and_put", 2),
        ("delete_where", 3),
    )
} | {
    "flush_at_limit_4": partial(put_flushes_at_the_limit, 4),
    "lost": buffer_is_lost,
    "odd_documents": odd_documents,
    "numbers": numbers_in_the_buffer,
}


@table(CASES_07)
def test_07_buffer_and_replacement(case: Case) -> None:
    case()


# ---------------------------------------------------------------------------------------------------------
# 08: searchers are pictures


# A picture is compared with itself, and what happens after it goes to the index alone: a defect in those
# calls shows in their own tests.

PICTURE_QUERIES: list[Query] = [
    Bool(),
    Term("title", "ant"),
    Term("body", "cat"),
    Term("tag", "red"),
    Range("n", 1, 2),
]
PICTURE_KEYS = [f"{p}{i}" for p in "abck" for i in range(8)] + ["a", "buffered", "z"]


def record(searcher: Answers) -> list[object]:
    """Everything a searcher says to fixed questions, scores and order included."""
    seen: list[object] = []
    for query in PICTURE_QUERIES:
        seen += [searcher.search(query, limit=EVERY), searcher.count(query)]
    seen.append(searcher.search(Bool(), limit=EVERY, sort=("n", "desc")))
    seen.append(searcher.facet("tag"))
    seen.append([searcher.get(key) for key in PICTURE_KEYS])
    return seen


def merge_all_segments(index: Index) -> None:
    index.flush()
    merge = index.begin_merge([info.name for info in index.segments() if info.live])
    merge.run()
    index.finish_merge(merge)


def later_put(d: Duo) -> None:
    d.ix.put("z", doc(1))
    d.ix.flush()


def later_replace(d: Duo) -> None:
    d.ix.put("a0", doc(9))
    d.ix.put("b1", {})


def later_delete(d: Duo) -> None:
    d.ix.delete("a0")
    d.ix.delete("c1")


def later_set_number(d: Duo) -> None:
    d.ix.set_number("a0", "n", 9)
    d.ix.set_number("b0", "n", None)


def later_delete_all(d: Duo) -> None:
    d.ix.delete_where(Bool())


def later_merge(d: Duo) -> None:
    d.ix.delete("a1")
    merge_all_segments(d.ix)


def later_commit_and_collect(d: Duo) -> None:
    d.ix.delete("a0")
    d.ix.commit()
    merge_all_segments(d.ix)
    d.ix.commit()


def later_rollback(d: Duo) -> None:
    d.ix.commit()
    d.ix.put("a0", doc(8))
    d.ix.rollback()
    d.ix.put("a1", doc(8))


def later_reopen(d: Duo) -> None:
    d.ix.delete_where(Bool())
    d.ix.commit()
    other = d.opened(d.d)
    other.put("a0", doc(3))
    other.commit()


LATER: dict[str, Callable[[Duo], None]] = {
    "put": later_put,
    "replace": later_replace,
    "delete": later_delete,
    "set_number": later_set_number,
    "delete_all": later_delete_all,
    "merge": later_merge,
    "commit_and_collect": later_commit_and_collect,
    "rollback": later_rollback,
    "reopen": later_reopen,
}


def picture(change: Callable[[Duo], None], flushed: bool) -> None:
    # §8: "a picture of the state at the moment it was opened; nothing changes it afterwards"
    d = Duo()
    three(d)
    if not flushed:
        d.put("buffered", doc(5))
    old = d.searcher()
    assert old
    same_documents(*old)
    before = record(old[0])
    change(d)
    assert record(old[0]) == before


def several_pictures() -> None:
    # §8: "a picture of the state at the moment it was opened; nothing changes it afterwards"
    d = Duo()
    pictures: list[tuple[Searcher, list[object]]] = []
    for i in range(7):
        d.ix.put(f"k{i}", doc(i))
        if i % 2:
            d.ix.set_number(f"k{i // 2}", "n", 70 + i)
        searcher = d.ix.searcher()
        pictures.append((searcher, record(searcher)))
        if i == 4:
            d.ix.delete("k1")
            merge_all_segments(d.ix)
    for searcher, seen in pictures:
        assert record(searcher) == seen


def paging_after_changes() -> None:
    # §5: after is "a hit of the same ranking from the same searcher": later changes do not disturb it.
    d = Duo()
    three(d)
    searcher = d.ix.searcher()
    sorts: tuple[Sort | None, ...] = (None, ("n", "asc"))
    for sort in sorts:
        full = searcher.search(Bool(), limit=EVERY, sort=sort)
        rest = searcher.search(Bool(), limit=EVERY, sort=sort, after=full[1])
        d.ix.delete(full[2].key)
        d.ix.put(full[1].key, doc(1))
        d.ix.set_number(full[3].key, "n", 100)
        merge_all_segments(d.ix)
        assert searcher.search(Bool(), limit=EVERY, sort=sort, after=full[1]) == rest


def shared_objects() -> None:
    # §2: "The index does not share mutable objects with the caller"
    d = Duo()
    tags = ["red", "blue"]
    fields: dict[str, str | int | list[str]] = {"tag": tags, "title": "ant", "n": 1}
    d.put("a", fields)
    early = d.searcher()
    assert early
    tags.append("green")
    fields["title"] = "bee"
    fields["n"] = 2
    for flushed in (False, True):
        if flushed:
            d.flush()
        before = record(early[0])
        got = early[0].get("a")
        assert got
        values = got["tag"]
        assert isinstance(values, list)
        values.append("black")
        got["n"] = 5
        got["extra"] = "x"
        facets = early[0].facet("tag")
        facets["red"] = 9
        hits = early[0].search(Bool())
        hits.clear()
        assert record(early[0]) == before
        same_documents(*early)
        d.check()


def changed_before_and_after() -> None:
    # §8: "nothing changes it afterwards", also where the same segment had changes before
    d = Duo()
    three(d)
    d.ix.set_number("a0", "n", 5)
    d.ix.delete("a1")
    searcher = d.ix.searcher()
    before = record(searcher)
    d.ix.set_number("a0", "n", 6)
    d.ix.set_number("a2", "n", 7)
    d.ix.delete("a3")
    assert record(searcher) == before
    d.ix.set_number("a0", "n", None)
    assert record(searcher) == before


CASES_08: dict[str, Case] = {
    name: partial(picture, change, flushed=at % 2 == 0) for at, (name, change) in enumerate(LATER.items())
} | {
    "several": several_pictures,
    "paging_after_changes": paging_after_changes,
    "shared_objects": shared_objects,
    "changed_before_and_after": changed_before_and_after,
}


@table(CASES_08)
def test_08_searchers_are_pictures(case: Case) -> None:
    case()


# ---------------------------------------------------------------------------------------------------------
# 09: facets and copies


def facets(d: Duo, query: Query | None = None) -> dict[str, int]:
    return d.ix.searcher().facet("tags", query or Bool())


def same_facets(d: Duo, queries: Sequence[Query]) -> None:
    """§5 facet, for every Keyword field."""
    searcher, snap = d.ix.searcher(), d.m.snapshot()
    for name, spec in d.schema.items():
        if isinstance(spec, Keyword):
            for query in (Bool(), *queries):
                assert searcher.facet(name, query) == snap.facet(name, query), (name, query)


def copies_count() -> None:
    # Copies change no document and no match, only statistics, so this one has to look at scores.
    # §3: copies are indexed values of the target field, so they count for its length, df and tf.
    d = Duo()
    d.put("a", {"title": "x y", "all": "x"})
    d.put("b", {"body": "x"})
    assert scores(d, Term("all", "x")) == {
        "a": round(bm25(2, 2, 2, 3, 2), 6),
        "b": round(bm25(2, 2, 1, 1, 2), 6),
    }
    d.check()


def facet_once_per_document() -> None:
    # §5: "A document counts once per value."
    d = Duo()
    d.put("a", {"tag": ["x", "x"], "tags": ["x", "y"]})
    d.put("b", {"tags": ["y", "y"]})
    assert facets(d) == {"x": 1, "y": 2}
    assert d.ix.searcher().facet("tag") == {"x": 1}
    same_facets(d, [Term("tags", "x")])


def facet_copies() -> None:
    # §5: "maps each indexed value of a Keyword field, copies included"; §3: copies are not in get.
    d = Duo()
    d.put("a", {"tag": ["X y", ""]})
    d.put("b", {"tags": "X y"})
    assert facets(d) == {"X y": 2, "": 1}
    assert d.ix.searcher().get("a") == {"tag": ["X y", ""]}
    assert d.ix.searcher().get("b") == {"tags": ["X y"]}
    same_facets(d, [Term("tags", "")])
    d.check([Term("tags", ""), Term("all", "x")])


def facet_text_copy() -> None:
    # §3: "Copies are analysed like values of the target field."
    d = Duo({"t": Text(copy_to=("k",)), "k": Keyword()})
    d.put("a", {"t": ["The Cat", "dog"], "k": "dog"})
    d.put("b", {"t": "The Cat"})
    assert d.ix.searcher().facet("k") == {"The Cat": 2, "dog": 1}
    same_facets(d, [Term("k", "dog")])


def facet_no_zeros() -> None:
    # §5: "Values with no matching document are left out."
    d = Duo()
    d.put("a", {"tag": "gone", "n": 1})
    d.put("b", {"tag": "kept", "n": 2})
    d.put("c", {"tag": "replaced"})
    d.flush()
    d.delete("a")
    d.put("c", {"tag": "kept"})

    def check() -> None:
        assert facets(d) == {"kept": 2}
        assert facets(d, Range("n", 2, 2)) == {"kept": 1}
        assert facets(d, Range("n", 3, 3)) == {}

    check()
    d.flush()
    check()
    same_facets(d, [Term("tags", "kept")])


def facet_with_queries() -> None:
    # §5: facet counts "the number of matching documents that have it".
    d = Duo()
    three(d)
    d.put("multi", {"tag": ["red", "other"], "tags": "extra", "body": "cat dog"})
    queries: list[Query] = [
        Term("body", "cat"),
        Bool(filter=(Term("body", "cat"),), must_not=(Term("tag", "red"),)),
        Bool(should=(Term("tag", "blue"), Term("tags", "extra"))),
        Term("body", "dog"),
        Term("body", "zzz"),
    ]
    searcher, snap = d.ix.searcher(), d.m.snapshot()
    for name in ("tag", "tags"):
        for query in queries:
            assert searcher.facet(name, query) == snap.facet(name, query), (name, query)


def facet_errors() -> None:
    # §5: "A field of another kind raises QueryError."
    d = Duo()
    for _ in range(2):
        searcher = d.ix.searcher()
        for name in ("title", "body", "n", "nope"):
            with pytest.raises(QueryError):
                searcher.facet(name)
        with pytest.raises(QueryError):
            searcher.facet("tag", Term("n", "1"))
        d.put("a", doc(0))


def several_targets() -> None:
    # §3: "Only a source's own values are copied, never values it received as a copy itself."
    d = Duo(
        {
            "s": Keyword(copy_to=("j", "k", "t")),
            "j": Keyword(),
            "k": Keyword(copy_to=("j",)),
            "t": Text(),
        }
    )
    d.put("a", {"s": ["One Two", "three"], "k": "four"})
    d.put("b", {"j": "three"})
    searcher = d.ix.searcher()
    assert searcher.facet("j") == {"One Two": 1, "three": 2, "four": 1}
    assert searcher.facet("k") == {"One Two": 1, "three": 1, "four": 1}
    same_facets(d, [Term("t", "two")])
    d.check([Term("t", "two")])


COPIES: dict[str, Case] = {
    # §3: "its own values in order, followed by the values copied ...: source fields in schema order"
    "copy_order": partial(
        copied,
        {"all": Text(gap=0), "x": Text(copy_to=("all",)), "y": Text(copy_to=("all",))},
        {"y": "d", "x": ["a", "b"], "all": "c"},
        [Phrase("all", "c a"), Phrase("all", "a b"), Phrase("all", "b d")],
        [Phrase("all", "d c"), Phrase("all", "b c"), Phrase("all", "d a")],
    ),
    # §3: "Only a source's own values are copied, never values it received as a copy itself."
    "no_transitive_copy": partial(
        copied,
        {"x": Text(copy_to=("y",)), "y": Text(copy_to=("z",)), "z": Text()},
        {"x": "deep", "y": "mid"},
        [Term("y", "deep"), Term("z", "mid")],
        [Term("z", "deep")],
    ),
    "mutual_copy": partial(
        copied,
        {"x": Text(copy_to=("y",)), "y": Text(copy_to=("x",))},
        {"x": "one two", "y": "two"},
        [Term("x", "one"), Term("x", "two"), Term("y", "one"), Term("y", "two"), Phrase("x", "one two")],
        [Phrase("x", "two one")],
    ),
    # §3: "Copies are analysed like values of the target field." and "A value of a Keyword field is one token"
    "text_to_keyword": partial(
        copied,
        {"t": Text(copy_to=("k",)), "k": Keyword()},
        {"t": "Hello World"},
        [Term("k", "Hello World")],
        [Term("k", "hello"), Term("k", "hello world")],
    ),
    "keyword_to_text": partial(
        copied,
        {"k": Keyword(copy_to=("t",)), "t": Text(gap=0)},
        {"k": ["Red-Blue", "green"]},
        [Phrase("t", "red blue green"), Term("k", "Red-Blue")],
        [Term("t", "Red-Blue"), Term("k", "red")],
    ),
    "target_analysis_not_source": partial(
        copied,
        {
            "s": Text(stopwords=frozenset({"the"}), synonyms={"big": ("huge",)}, copy_to=("t",)),
            "t": Text(stopwords=frozenset({"cat"}), synonyms={"cat": ("lion",), "big": ("vast",)}),
        },
        {"s": "the big cat"},
        [Term("t", "the"), Term("t", "vast"), Term("s", "huge"), Term("s", "cat")],
        [Term("t", "huge"), Term("t", "cat"), Term("t", "lion"), Term("s", "the")],
    ),
    # §3: "its own values in order, followed by the values copied from every field that names it ...:
    # source fields in schema order"
    "own_values_first": partial(
        copied,
        {"s": Text(copy_to=("t",)), "u": Text(copy_to=("t",)), "t": Text(gap=0)},
        {"t": "own", "u": "second", "s": "first"},
        [Phrase("t", "own first second")],
        [Phrase("t", "first own"), Phrase("t", "second first")],
    ),
    # §3: a copy of an empty Keyword value is one token too.
    "empty_value_copy": partial(
        copied,
        {"k": Keyword(copy_to=("j",)), "j": Keyword()},
        {"k": ["", "X y"]},
        [Term("k", ""), Phrase("k", ""), Term("j", ""), Term("j", "X y"), Phrase("j", "X y")],
        [Term("k", "x y"), Term("k", "X")],
    ),
}

CASES_09: dict[str, Case] = {
    "once_per_document": facet_once_per_document,
    "copies": facet_copies,
    "text_copy": facet_text_copy,
    "no_zeros": facet_no_zeros,
    "with_queries": facet_with_queries,
    "errors": facet_errors,
    "several_targets": several_targets,
    "copies_count": copies_count,
}
CASES_09 |= COPIES


@table(CASES_09)
def test_09_facets_and_copies(case: Case) -> None:
    case()


# ---------------------------------------------------------------------------------------------------------
# 10: commits and crashes


def merge_twice(d: Duo) -> None:
    d.flush()
    d.merge(d.live_segments()[:2])
    d.merge(d.live_segments())


def captured(steps: Sequence[Callable[[Duo], object]]) -> None:
    # §7: "Later calls do not change what it captured." and publish "makes the pending commit the last"
    d = Duo()
    three(d)
    d.commit()
    d.put("buffered", doc(6))
    d.prepare()
    d.check_crash()
    for step in steps:
        step(d)
    d.check_crash()
    d.publish()
    d.check()
    d.check_crash()
    d.rollback()
    d.check()
    d.reopen()
    d.check()


CHANGES: dict[str, list[Callable[[Duo], object]]] = {
    "put": [lambda d: d.put("z", doc(1)), lambda d: d.flush()],
    "replace": [lambda d: d.put("a0", doc(9)), lambda d: d.put("buffered", doc(2))],
    "delete": [lambda d: d.delete("a0"), lambda d: d.delete("buffered")],
    "delete_where": [lambda d: d.delete_where(Term("tag", "red"))],
    "set_number": [lambda d: d.set_number("a0", "n", 9), lambda d: d.set_number("buffered", "n", 8)],
    "merges": [merge_twice],
}


def commit_errors() -> None:
    # §7: "CommitError is raised by prepare_commit and commit if a commit is pending,
    # by publish and cancel_commit if none is."
    d = Duo()
    d.publish()
    d.cancel()
    d.put("a", doc(0))
    d.prepare()
    d.put("b", doc(1))
    d.prepare()
    d.commit()
    d.check()
    d.publish()
    d.publish()
    d.cancel()
    d.check_crash()


def cancel_and_again() -> None:
    # §7: "cancel_commit() drops the pending commit."
    d = Duo()
    d.put("a", doc(0))
    d.commit()
    d.put("b", doc(1))
    d.prepare()
    d.put("c", doc(2))
    d.cancel()
    d.check_crash()
    d.check()
    d.publish()
    d.commit()
    d.check_crash()
    d.reopen()
    d.check()


def rollback_drops_pending() -> None:
    # §7: rollback "ends all open merges (they are then not open) and drops a pending commit."
    d = Duo()
    d.put("a", doc(0))
    d.commit()
    d.put("b", doc(1))
    d.prepare()
    d.rollback()
    d.publish()
    d.cancel()
    d.check()
    d.rollback()
    d.check()
    d.commit()
    d.check_crash()


def holds() -> None:
    # §7: "Holding it again changes nothing. release raises CommitError if the generation is not held."
    d = Duo()
    d.put("a", doc(0))
    d.commit()
    first = d.m.last
    d.release(first)
    d.hold()
    d.hold()
    d.put("b", doc(1))
    d.prepare()
    d.hold()  # the last commit, not the pending one
    d.publish()
    second = d.m.last
    d.hold()
    d.put("c", doc(2))
    d.commit()
    d.check_crash()
    # §7: "Held generations stay held." through a rollback
    d.put("d", doc(3))
    d.rollback()
    d.commit()
    d.check_crash()
    d.release(first)
    d.release(first)
    d.check_crash()
    d.commit()
    with pytest.raises(CommitError):
        d.opened(d.d.crash(), first)
    holds_state(d.opened(d.d.crash(), second), d.schema, d.m.commits[second])
    d.release(second)
    d.release(second)


def reopen_old() -> None:
    # §7: publish returns a generation "greater than that of any commit in the directory"
    d = Duo()
    d.put("a", doc(0))
    d.commit()
    d.hold()
    old = d.m.last
    d.put("b", doc(1))
    d.commit()
    newer = d.m.last
    d.reopen(old, crash=False)
    d.check_crash()
    holds_state(d.opened(d.d.crash(), newer), d.schema, d.m.commits[newer])
    d.put("c", doc(2))
    # §7: the opened generation "becomes the last commit of the new Index"
    d.rollback()
    d.check()
    d.put("c", doc(2))
    d.commit()
    assert d.m.last > newer
    d.check_crash()
    d.check_files()
    d.reopen()
    d.check()
    # Holds belong to the Index object: nothing keeps the older commits now.
    for generation in (old, newer):
        with pytest.raises(CommitError):
            d.opened(d.d.crash(), generation)


def unknown_generation() -> None:
    d = Duo()
    d.put("a", doc(0))
    d.commit()
    for generation in (d.m.last + 1, d.m.last + 1000, -5):
        # §7: "A generation that is not there raises CommitError."
        with pytest.raises(CommitError):
            d.opened(d.d.crash(), generation)
        d.release(generation)  # not held either
    d.check()


def create_is_durable() -> None:
    # §7: "A commit is a durable copy"; "Index.create makes the first one, of the empty state."
    d = Duo()
    holds_state(d.opened(d.d.crash()), d.schema, ())
    holds_state(d.opened(d.d.crash(), d.m.last), d.schema, ())
    d.reopen()
    d.check()
    d.commit()
    d.check_crash()


def watched(d: Duo, call: Callable[[], object]) -> None:
    """§7: "At every moment, also between any two operations on the directory, directory.crash() holds
    the last commit and all held ones, complete"."""
    before, last = max(d.m.commits), d.m.last
    snapshots: list[Spy] = []
    d.d.hook = lambda: snapshots.append(d.d.crash())
    call()
    d.d.hook = None
    snapshots.append(d.d.crash())
    newest = max(d.m.commits)
    switched = False
    for snapshot in snapshots:
        index = d.opened(snapshot.crash())
        generation = index.hold()
        # "Until publish has ... made the new commit valid, open without a generation gives the same
        # commit as before the call."
        if generation != before:
            assert generation == newest, (generation, before, newest)
            switched = True
        else:
            assert not switched
        holds_state(index, d.schema, d.m.commits[generation])
        for wanted in {generation, *d.m.held, *(() if switched else (last,))}:
            holds_state(d.opened(snapshot.crash(), wanted), d.schema, d.m.commits[wanted])
    assert d.opened(snapshots[-1].crash()).hold() == newest


def crash_anywhere(hold: bool, merging: bool) -> None:
    # §7: "At every moment, also between any two operations on the directory" (see watched).
    d = Duo(config=Config(buffer_docs=3, max_segments=2))

    def put(key: str, i: int) -> None:
        watched(d, partial(d.put, key, doc(i)))

    for i in range(5):
        put(f"k{i}", i)
    watched(d, d.commit)
    if hold:
        watched(d, d.hold)
    put("k0", 7)
    watched(d, partial(d.delete, "k1"))
    o = d.begin(d.live_segments()) if merging else None
    if o:
        watched(d, partial(d.run, o))
    watched(d, d.commit)
    if o:
        watched(d, partial(d.finish, o))
    watched(d, partial(d.set_number, "k2", "n", 30))
    watched(d, d.prepare)
    put("k9", 9)
    watched(d, d.publish)
    if hold:
        watched(d, d.hold)
    watched(d, partial(d.delete_where, Term("tag", "red")))
    watched(d, d.maybe_merge)
    watched(d, d.commit)
    if hold:
        watched(d, partial(d.release, min(d.m.held)))
    put("k10", 10)
    watched(d, d.rollback)
    put("k11", 11)
    watched(d, d.commit)
    watched(d, d.commit)
    d.check()


def crash_publishing_after_old() -> None:
    # §7: the newer commit is still what open gives until the new one is valid.
    d = Duo()
    d.put("a", doc(0))
    d.commit()
    d.hold()
    old = d.m.last
    d.put("b", doc(1))
    d.commit()
    d.reopen(old)
    watched(d, partial(d.put, "c", doc(2)))
    watched(d, d.prepare)
    watched(d, d.publish)
    d.check()


# Commits and open merges. Nothing is deleted and no number changes while a merge is open: what a merge
# keeps of those is test_01's and test_02's.


def commit_between_run_and_finish() -> None:
    # §7: "A commit is a durable copy of the state."; §6 lets it come between run and finish.
    d = Duo()
    a, _, c = three(d)
    d.delete("a1")
    o = d.begin([a, c])
    assert o
    d.run(o)
    d.put("new", doc(1))
    d.commit()
    d.check_crash()
    d.finish(o)
    d.check()
    d.commit()
    d.check_crash()
    d.reopen()
    d.check()


def rollback_ends_merge() -> None:
    # §7: "rollback() returns to the state of the last commit. It ends all open merges"
    d = Duo()
    a, _, c = three(d)
    d.commit()
    d.delete("a1")
    o = d.begin([a, c])
    assert o
    d.run(o)
    d.put("new", doc(1))
    d.rollback()
    d.finish(o)
    d.abort(o)
    d.run(o)
    d.check()
    d.merge(d.live_segments())
    d.commit()
    d.check_crash()
    d.check()


def prepare_finish_publish() -> None:
    # §7: "prepare_commit() captures the state for a commit ... Later calls do not change what it captured."
    d = Duo()
    a, _, c = three(d)
    o = d.begin([a, c])
    assert o
    d.run(o)
    d.prepare()
    d.put("new", doc(1))
    d.finish(o)
    d.publish()
    d.check()
    d.check_crash()
    d.reopen()
    d.check()


def held_then_merge() -> None:
    # §7: "hold() ... keeps that commit until release(generation)."
    d = Duo()
    a, _, c = three(d)
    d.commit()
    d.hold()
    held = d.m.last
    d.delete_where(Term("tag", "green"))
    d.merge([a, c])
    d.commit()
    d.check_crash()
    d.reopen(held)
    d.check()
    d.delete("a0")
    d.commit()
    d.check_crash()


def numbers_commit_between() -> None:
    # §7: "A commit is a durable copy of the state." (§6: also in the middle of a merge)
    d = Duo()
    a, _, c = three(d)
    d.set_number("a0", "n", 10)
    o = d.begin([a, c])
    assert o
    d.run(o)
    d.commit()
    d.check_crash()
    d.finish(o)
    d.set_number("c0", "n", 14)
    d.commit()
    d.check_crash()
    d.reopen()
    check_numbers(d)


def numbers_prepare_publish() -> None:
    # §7: "Later calls do not change what it captured."
    d = Duo()
    three(d)
    d.set_number("a0", "n", 21)
    d.prepare()
    d.set_number("a0", "n", 22)
    d.set_number("c0", "n", None)
    d.publish()
    d.check(NUMBER_QUERIES)
    d.check_crash()
    d.commit()
    d.check_crash()
    d.reopen()
    check_numbers(d)


def numbers_rollback() -> None:
    # §7: rollback returns to the state of the last commit, numbers included.
    d = Duo()
    a, _, c = three(d)
    d.set_number("a0", "n", 5)
    d.commit()
    d.set_number("a0", "n", 6)
    d.set_number("c0", "n", None)
    o = d.begin([a, c])
    assert o
    d.run(o)
    d.rollback()
    d.check(NUMBER_QUERIES)
    d.set_number("a1", "n", 8)
    d.commit()
    d.check_crash()
    check_numbers(d)


CASES_10: dict[str, Case] = {f"captured_{k}": partial(captured, v) for k, v in CHANGES.items()} | {
    "commit_between_run_and_finish": commit_between_run_and_finish,
    "rollback_ends_merge": rollback_ends_merge,
    "prepare_finish_publish": prepare_finish_publish,
    "held_then_merge": held_then_merge,
    "numbers_between_run_and_finish": numbers_commit_between,
    "numbers_prepare_publish": numbers_prepare_publish,
    "numbers_rollback": numbers_rollback,
    "commit_errors": commit_errors,
    "cancel": cancel_and_again,
    "rollback_drops_pending": rollback_drops_pending,
    "holds": holds,
    "reopen_old": reopen_old,
    "unknown_generation": unknown_generation,
    "create_is_durable": create_is_durable,
    "crash_anywhere": partial(crash_anywhere, False, False),
    "crash_anywhere_held": partial(crash_anywhere, True, False),
    "crash_anywhere_merging": partial(crash_anywhere, True, True),
    "crash_publishing_after_old": crash_publishing_after_old,
}


@table(CASES_10)
def test_10_commits_and_crashes(case: Case) -> None:
    case()


# ---------------------------------------------------------------------------------------------------------
# 11: failed calls change nothing


def busy(merging: bool, config: Config | None = None) -> Duo:
    """Commits, a hold, several segments, pending changes, a filled buffer and perhaps open merges.

    After the merges have begun, only documents outside them change: deletes during a merge are test_01's.
    """
    d = Duo(config=config or Config(buffer_docs=3, max_segments=2))
    a, b, c = (
        d.segment({f"{p}{i}": doc(at + i) for i in range(2)}) for p, at in (("a", 0), ("b", 2), ("c", 4))
    )
    d.commit()
    d.hold()
    d.segment({"e0": {**doc(6), "tag": "outside"}, "e1": doc(7)})
    d.commit()
    d.delete("a0")
    d.set_number("b1", "n", 17)
    if merging:
        first, second = d.begin([a, b]), d.begin([c])
        assert first and second
        d.run(first)
    d.put("new", doc(8))
    d.put("newer", doc(9))
    return d


def wind_down(d: Duo) -> None:
    for o in [o for o in d.merges if o.open]:
        if not o.ran:
            d.run(o)
        d.finish(o)
    if d.m.pending is not None:
        d.publish()
    d.check()
    d.commit()
    d.check_crash()
    d.reopen()
    d.check()


def inject(setup: Callable[[], Duo], call: Callable[[Duo], bool]) -> None:
    """Fail the first, second, ... directory operation of a call until the call meets no failure."""
    for k, look in itertools.product(range(300), (False, True)):
        d = setup()
        fired = d.d.fired
        d.fail = k
        ok = call(d)
        hit = d.d.fired > fired
        # §1: "the state, ... open merges, a pending commit, held generations, and what a crash would leave"
        d.check_crash()
        if not ok:
            # "Every later call behaves as if the failed one had not been made"
            if look:
                d.check()
            assert call(d), "the call fails without an injected failure"
        d.check(full=False)
        wind_down(d)
        if not hit:
            return
    raise AssertionError("the call never stops writing")


def first_merge(d: Duo) -> Merging:
    return next(o for o in d.merges if o.open)


def with_merge(merging: bool) -> Duo:
    d = busy(merging)
    if not merging:
        o = d.begin(d.live_segments()[:3])
        assert o
    else:
        o = d.begin(d.live_segments()[:1])
        assert o
        d.merges.reverse()
    return d


def with_pending(merging: bool) -> Duo:
    d = busy(merging)
    d.prepare()
    d.put("after", doc(10))
    return d


def search_call(d: Duo) -> bool:
    opened = d.searcher()
    if opened is None:
        return False
    same_documents(*opened)
    return True


CALLS: dict[str, tuple[Callable[[bool], Duo], Callable[[Duo], bool]]] = {
    # §2/§6: the put that brings the buffer to buffer_docs flushes and can fail; the old document stays.
    "put_flushing": (busy, lambda d: d.put("e1", doc(11))),
    "flush": (busy, Duo.flush),
    "searcher": (busy, search_call),
    "delete_where": (busy, lambda d: d.delete_where(Term("tag", "outside"))),
    "prepare_commit": (busy, Duo.prepare),
    # §7: "If it raises StorageError, the commit is still pending."
    "publish": (with_pending, Duo.publish),
    # §7: "commit() is prepare_commit() and publish() in one call; if it fails, no commit is pending."
    "commit": (busy, Duo.commit),
    "rollback": (busy, Duo.rollback),
    # §6: run "can be repeated after a StorageError"
    "merge_run": (with_merge, lambda d: d.run(next(o for o in d.merges if o.open and not o.ran))),
}


def call_fails(name: str, merging: bool) -> None:
    setup, call = CALLS[name]
    inject(partial(setup, merging), call)


def publish_fails_then_cancel() -> None:
    # §7: "If it raises StorageError, the commit is still pending."
    for k in itertools.count():
        d = with_pending(False)
        d.fail = k
        ok = d.publish()
        if ok:
            return
        d.cancel()
        d.check()
        d.publish()
        d.commit()
        d.check_crash()


def maybe_merge_many() -> None:
    # §1: "maybe_merge may keep the merges it completed before the one that failed."
    def setup() -> Duo:
        d = Duo(config=Config(max_segments=1))
        for p in range(5):
            d.segment({f"{p}-{i}": doc(p + i) for i in range(2)})
        d.commit()
        return d

    inject(setup, Duo.maybe_merge)


def create_fails() -> None:
    # §1: "A failed call changes nothing."; §7: "Index.create makes the first one"
    for k in itertools.count():
        directory = Spy()
        directory.fail_after(k)
        try:
            index = Index.create(directory, SCHEMA)
        except StorageError:
            assert directory.fired
            # create needs an empty directory; what a failed one left behind is in the way.
            if directory.names():
                directory = Spy()
            index = Index.create(directory, SCHEMA)
        hit = directory.fired
        directory.fail_after(None)
        index.put("a", doc(0))
        generation = index.commit()
        opened = Index.open(directory.crash(), SCHEMA)
        assert opened.hold() == generation
        assert opened.searcher().count(Bool()) == 1
        if not hit:
            return


def open_fails() -> None:
    # §1: "A failed call changes nothing": the commits are still there.
    d = busy(False)
    d.prepare()
    for k in itertools.count():
        directory = d.d.crash()
        directory.fail_after(k)
        try:
            d.opened(directory)
        except StorageError:
            assert directory.fired
        hit = directory.fired
        directory.fail_after(None)
        for generation in {d.m.last, *d.m.held}:
            holds_state(d.opened(directory.crash(), generation), d.schema, d.m.commits[generation])
        index = d.opened(directory)
        holds_state(index, d.schema, d.m.commits[d.m.last])
        index.put("z", doc(1))
        index.commit()
        assert d.opened(directory.crash()).searcher().count(Bool()) == len(d.m.commits[d.m.last]) + 1
        if not hit:
            return


BAD_FIELDS: list[dict[str, object]] = [
    {"nope": "x"},
    {"title": 1},
    {"title": ["a", 1]},
    {"title": None},
    {"title": ("a",)},
    {"tag": b"x"},
    {"n": "1"},
    {"n": True},
    {"n": 1.5},
    {"n": None},
    {"n": [1]},
    {"title": "fine", "n": "bad"},
]


def bad_documents() -> None:
    # §2: "put(key, fields) checks the document before it does anything."
    d = busy(True)  # the next new document would make the put flush
    for key in ("a1", "new", "unused"):
        for fields in BAD_FIELDS:
            d.raises(DocumentError, partial(d.ix.put, key, fields))  # type: ignore[arg-type]
    d.check()
    wind_down(d)


def bad_numbers() -> None:
    # §2: "An unknown field, a field of another kind or a wrong type raises DocumentError,
    # whether or not the key exists."
    d = busy(False)
    for key in ("b0", "new", "a0", "absent"):
        for name, value in (("nope", 1), ("title", 1), ("tag", None), ("n", "1"), ("n", True), ("n", 1.0)):
            d.raises(DocumentError, partial(d.ix.set_number, key, name, value))  # type: ignore[arg-type]
    wind_down(d)


BAD_QUERIES: list[Query] = [
    Term("n", "1"),
    Term("nope", "x"),
    Phrase("n", "1"),
    Phrase("nope", "x"),
    Phrase("body", "cat", -1),
    Phrase("body", "", -1),
    Range("body", 0, 1),
    Range("tag"),
    Range("nope"),
    Bool(must=(Term("n", "1"),)),
    Bool(should=(Bool(), Term("nope", "x"))),
    Bool(must_not=(Phrase("body", "a", -2),)),
    Bool(filter=(Range("title"),)),
    Bool(must=(Term("body", "zzz"), Bool(should=(Range("all"),)))),
]


def bad_queries(empty: bool) -> None:
    # §4: "QueryError is raised ... anywhere in a query, regardless of what the index contains."
    d = Duo() if empty else busy(False)
    searcher = d.ix.searcher()
    for query in BAD_QUERIES:
        with pytest.raises(QueryError):
            searcher.search(query)
        with pytest.raises(QueryError):
            searcher.count(query)
        with pytest.raises(QueryError):
            searcher.facet("tag", query)
        d.raises(QueryError, partial(d.ix.delete_where, query))
    # §5: "A sort field that is unknown or not a Number, or another direction, raises QueryError."
    for sort in (("body", "asc"), ("nope", "asc"), ("n", "up"), ("tag", "desc")):
        with pytest.raises(QueryError):
            searcher.search(Bool(), sort=sort)
    wind_down(d)


def bad_merges() -> None:
    # §6: "MergeError is raised"; §1: "A failed call changes nothing": no merge is left open.
    d = busy(True)
    free = d.live_segments()
    taken = sorted(d.merging())
    for names in (
        [],
        ["no such segment"],
        [*free, "no such segment"],
        [free[0], free[0]],
        [*free, taken[0]],
        [taken[-1]],
    ):
        assert d.begin(names) is None
    # None of the failed calls may have marked a segment as being merged.
    o = d.begin(free)
    assert o
    d.finish(o)
    d.run(o)
    d.run(o)
    d.finish(o)
    d.run(o)
    d.finish(o)
    d.abort(o)
    wind_down(d)


def bad_commits() -> None:
    # §7: "CommitError is raised by prepare_commit and commit if a commit is pending"
    d = busy(False)
    d.publish()
    d.cancel()
    d.release(d.m.last)
    d.release(10**9)
    d.prepare()
    d.prepare()
    d.commit()
    for generation in (10**9, -1):
        with pytest.raises(CommitError):
            d.opened(d.d.crash(), generation)
    wind_down(d)


CASES_11: dict[str, Case] = {
    f"{name}-{'merging' if merging else 'idle'}": partial(call_fails, name, merging)
    for name, merging in (
        ("put_flushing", False),
        ("put_flushing", True),
        ("flush", False),
        ("searcher", False),
        ("searcher", True),
        ("delete_where", False),
        ("delete_where", True),
        # Calls that commit or roll back are tried without open merges: merges across commits are test_10's.
        ("prepare_commit", False),
        ("publish", False),
        ("commit", False),
        ("rollback", False),
        ("merge_run", True),
    )
}
CASES_11 |= {
    "publish_then_cancel": publish_fails_then_cancel,
    "maybe_merge_many": maybe_merge_many,
    "create": create_fails,
    "open": open_fails,
    "bad_documents": bad_documents,
    "bad_numbers": bad_numbers,
    "bad_queries": partial(bad_queries, False),
    "bad_queries_empty": partial(bad_queries, True),
    "bad_merges": bad_merges,
    "bad_commits": bad_commits,
}


@table(CASES_11)
def test_11_failed_calls_change_nothing(case: Case) -> None:
    case()


# ---------------------------------------------------------------------------------------------------------
# 12: files and holds


def filled() -> Duo:
    d = Duo(config=Config(buffer_docs=3, max_segments=2))
    for p, at in (("a", 0), ("b", 2), ("c", 4)):
        d.segment({f"{p}{i}": doc(at + i) for i in range(2)})
    return d


def finish_with_files(d: Duo) -> None:
    d.commit()
    d.check_files()
    d.check_crash()


def files_plain() -> None:
    # §7: "every file in the directory is needed"
    d = Duo()
    finish_with_files(d)
    d.put("a", doc(0))
    finish_with_files(d)
    finish_with_files(d)


def files_after(steps: Sequence[Callable[[Duo], object]]) -> None:
    # §7: after a publish "every file in the directory is needed", whatever came before it.
    d = filled()
    d.commit()
    for step in steps:
        step(d)
    finish_with_files(d)
    d.reopen()
    finish_with_files(d)


def abort_after_run(d: Duo) -> None:
    o = d.begin(d.live_segments())
    assert o
    d.run(o)
    d.abort(o)


def numbers_and_deletes(d: Duo) -> None:
    # A segment each time: what a second change to one segment must keep is test_10's.
    for number, gone in (("a0", "a1"), ("b0", "b1"), ("c0", "c1")):
        d.set_number(number, "n", 9)
        d.delete(gone)
        d.commit()
        d.check_files()


def merge_all(d: Duo) -> None:
    d.delete("a0")
    d.commit()
    d.merge(d.live_segments())


FILE_HISTORIES: dict[str, list[Callable[[Duo], object]]] = {
    "numbers_and_deletes": [numbers_and_deletes],
    "merged": [merge_all],
    "emptied": [lambda d: d.delete_where(Bool())],
    # §6: finish_merge and abort_merge write nothing, and what run wrote for an aborted merge is not needed.
    "aborted_merge": [abort_after_run],
    "rolled_back": [
        lambda d: d.put("z", doc(1)),
        lambda d: d.flush(),
        merge_twice,
        lambda d: d.rollback(),
    ],
    "cancelled": [lambda d: d.put("z", doc(1)), lambda d: d.prepare(), lambda d: d.cancel()],
}


def files_run_before_abort_after_prepare() -> None:
    # §7: with "no merge is open" at publish, an aborted merge's output is not needed.
    d = filled()
    o = d.begin(d.live_segments())
    assert o
    d.run(o)
    d.prepare()
    d.abort(o)
    d.publish()
    d.check_files()


def files_after_failures(name: str) -> None:
    # §7: "Files left over from a crash or a failure do no harm." They are not needed after a publish.
    for k in itertools.count():
        d = filled()
        d.put("z", doc(3))
        # The calls go to the index alone: that they change nothing when they fail is test_11's matter.
        merge = d.ix.begin_merge(d.live_segments()) if name == "run" else None
        fired = d.d.fired
        d.d.fail_after(k)
        try:
            if merge:
                merge.run()
            else:
                d.ix.prepare_commit()
        except StorageError:
            assert d.d.fired > fired
        else:
            if not merge:
                d.ix.cancel_commit()
        d.d.fail_after(None)
        if merge:
            d.ix.abort_merge(merge)
        else:
            d.reopen(crash=False)
        finish_with_files(d)
        if d.d.fired == fired:
            return


def files_after_crash() -> None:
    # §7: "Files left over from a crash or a failure do no harm."
    d = filled()
    d.commit()
    d.put("z", doc(3))
    o = d.begin(d.live_segments())
    assert o
    d.run(o)
    d.prepare()
    d.reopen(crash=False)
    finish_with_files(d)
    d.put("z", doc(3))
    d.flush()
    d.put("y", doc(4))
    d.prepare()
    d.reopen()
    finish_with_files(d)


def files_held() -> None:
    d = filled()
    d.commit()
    d.hold()
    first = d.m.last
    d.merge(d.live_segments())
    d.delete("a0")
    finish_with_files(d)
    d.hold()
    second = d.m.last
    d.put("a1", doc(7))
    d.set_number("b0", "n", 9)
    finish_with_files(d)
    for generation in (first, second):
        holds_state(d.opened(d.d.crash(), generation), d.schema, d.m.commits[generation])
    # §7: released, not the last: gone when the next publish returns.
    d.release(first)
    finish_with_files(d)
    d.release(second)
    finish_with_files(d)


def files_reopen_drops_holds() -> None:
    # §7: "Holds belong to the Index object, not to the directory."
    d = filled()
    d.commit()
    d.hold()
    d.put("z", doc(1))
    d.commit()
    d.reopen()
    finish_with_files(d)


# The cost of files (§7 Cost).


def no_reads() -> None:
    # §7: "Searchers, delete, set_number, begin_merge, finish_merge and abort_merge do not read files"
    d = Duo()
    three(d)
    d.commit()
    d.reopen()
    opened = d.searcher()
    assert opened

    def free(call: Callable[[], object]) -> None:
        reads = d.d.reads
        call()
        assert d.d.reads == reads, call

    free(partial(record, opened[0]))
    free(partial(d.ix.delete, "a0"))
    free(partial(d.ix.set_number, "a1", "n", 8))
    a, b, c = d.live_segments()
    first = d.begin([a, b])
    assert first
    free(partial(d.ix.abort_merge, first.merge))
    merges: list[Merge] = []
    free(lambda: merges.append(d.ix.begin_merge([a, c])))
    merges[0].run()
    free(partial(d.ix.finish_merge, merges[0]))
    d.ix.put("z", doc(1))
    free(partial(record, d.ix.searcher()))


def no_writes(merging: bool) -> None:
    # §7: "finish_merge, abort_merge, delete, set_number and all methods of searchers do not write any."
    d = Duo()
    three(d)
    d.put("buffered", doc(1))
    opened = d.searcher()
    assert opened

    def quiet(call: Callable[[], object]) -> None:
        before = d.d.mutations, d.d.written
        call()
        assert (d.d.mutations, d.d.written) == before, call

    a, b, c = d.live_segments()[:3]
    first, second = d.begin([a, b]), d.begin([c])
    assert first and second
    if merging:
        d.run(first)
        d.run(second)
    quiet(partial(record, opened[0]))
    for key in ("a0", "b1", "c2", "buffered", "absent"):
        quiet(partial(d.ix.set_number, key, "n", 8))
        quiet(partial(d.ix.delete, key))
    if merging:
        quiet(partial(d.ix.finish_merge, first.merge))
        quiet(partial(d.ix.abort_merge, second.merge))
    else:
        quiet(partial(d.ix.abort_merge, first.merge))
        quiet(partial(d.ix.abort_merge, second.merge))


def small_commit(sizes: Sequence[int], ops: str, reopen: bool) -> None:
    """§7 Small commits: a series of one commit, after only delete and set_number."""
    rng = random.Random(1)
    d = Duo({"body": Text(), "n": Number()})
    keys: list[str] = []
    for part, size in enumerate(sizes):
        for i in range(size):
            keys.append(f"{part}-{i}")
            text = " ".join(f"w{rng.randrange(10**6)}" for _ in range(200))
            d.ix.put(keys[-1], {"body": text, "n": i})
        d.ix.flush()
    d.ix.commit()
    if reopen:
        d.ix = d.opened(d.d)
    else:
        d.ix.rollback()  # ends the series that the storing commit began
    infos = d.ix.segments()
    stored = sum(info.docs for info in infos)
    changed = 0
    for i, key in enumerate(keys):
        if "delete" in ops and i % 3 == 0:
            assert d.ix.delete(key)
            changed += 1
        elif "set" in ops:
            assert d.ix.set_number(key, "n", 1000 + i)
            changed += 1
    before = d.d.written
    d.ix.commit()
    allowed = series_bytes(1, len(infos), changed, stored)
    assert d.d.written - before <= allowed, f"wrote {d.d.written - before} bytes, at most {allowed:.0f}"
    left = [k for i, k in enumerate(keys) if not ("delete" in ops and i % 3 == 0)]
    searcher = d.opened(d.d.crash()).searcher()
    assert searcher.count(Bool()) == len(left)
    got = searcher.get(left[-1])
    assert got and got["n"] == (1000 + keys.index(left[-1]) if "set" in ops else sizes[-1] - 1)


def not_written_again(tail: str) -> None:
    # §7: "A commit does not write a segment again that is already in a file"
    rng = random.Random(2)
    d = Duo({"body": Text(), "n": Number()})
    for i in range(300):
        d.ix.put(f"k{i}", {"body": " ".join(f"w{rng.randrange(10**6)}" for _ in range(200))})
    d.ix.commit()
    first = d.d.written
    assert first > 100_000  # nothing shorter can hold this text
    if tail != "nothing":
        d.ix.put("small", {"body": "x"})
    if tail == "flushed":
        d.ix.flush()
        d.ix.delete("k0")
    d.ix.commit()
    assert d.d.written - first < first // 20
    if tail == "nothing":
        d.ix = d.opened(d.d)
        d.ix.commit()
        assert d.d.written - first < first // 20


# §7 Small commits.
#
# "A series begins with the first commit after create, after open or after a successful call that is not one
# of delete, delete_where, set_number, segments, searcher, prepare_commit, publish, cancel_commit, commit,
# hold and release". It is bounded as a whole, and only "if the first commit of the series stores no new
# segment": the cases begin theirs after a rollback or an open, when everything is in files already.

SMALL: Schema = {"f": Text(), "n": Number(), "m": Number()}


def series_bytes(commits: int, s: int, changes: int, n: int) -> float:
    return commits * (400 + 200 * s) + 60 * changes * (1 + math.log2(1 + n)) + 40 * n


class Series:
    def __init__(self, d: Duo) -> None:
        self.d = d
        self.restart()

    def restart(self) -> None:
        """After a call that ends a series, when the last commit holds every segment."""
        self.commits = self.changes = self.written = self.prepared = 0
        self.most = self.shape()  # the greatest S and n since the commit before the series

    def begin(self) -> None:
        # rollback is not on the list, and with nothing to undo it leaves no new segment behind.
        self.d.rollback()
        self.restart()

    # "delete, delete_where, set_number, ..."

    def delete(self, key: str) -> None:
        existed = self.d.m.find(key) is not None
        self.d.delete(key)
        self.changes += existed

    def set_number(self, key: str, name: str, value: int | None) -> None:
        existed = self.d.m.find(key) is not None
        self.d.set_number(key, name, value)
        self.changes += existed

    def delete_where(self, query: Query) -> None:
        before = len(self.d.m.docs)
        self.d.delete_where(query)
        self.changes += before - len(self.d.m.docs)

    def commit(self, *, check: bool = True) -> bool:
        before = self.d.d.written
        if not self.d.commit():
            return False
        self._published(self.d.d.written - before, check)
        return True

    def prepare(self) -> bool:
        before = self.d.d.written
        if not self.d.prepare():
            return False
        self.prepared = self.d.d.written - before
        return True

    def publish(self, *, check: bool = True) -> bool:
        before = self.d.d.written
        if not self.d.publish():
            return False
        self._published(self.prepared + self.d.d.written - before, check)
        return True

    def cancel(self) -> None:
        self.d.cancel()
        self.prepared = 0

    def shape(self) -> tuple[int, int]:
        """S and n."""
        infos = self.d.ix.segments()
        return len(infos), sum(i.docs for i in infos)

    def _published(self, written: int, check: bool) -> None:
        self.commits += 1
        self.written += written
        s, n = self.shape()
        # "all these commits together have written at most
        # C*(400 + 200*S) + 60*D*(1 + log2(1 + n)) + 40*n bytes"
        self.most = max(self.most[0], s), max(self.most[1], n)
        allowed = series_bytes(self.commits, self.most[0], self.changes, self.most[1])
        assert self.written <= allowed, (
            f"a series of {self.commits} commits wrote {self.written} bytes, at most {allowed:.0f} "
            f"(D={self.changes}, S and n at most {self.most})"
        )
        # "the last commit needs at most 3 + S*(2 + log2(1 + n)) files"; without holds, all there are
        # (§7 Files) are needed by it.
        if not self.d.m.held - {self.d.m.last}:
            files = len(self.d.d.names())
            most = 3 + s * (2 + math.log2(1 + n))
            assert files <= most, f"{files} files, at most {most:.0f} (S={s}, n={n})"
        if check:
            self.check_state()

    def check_state(self) -> None:
        """§7: a crash leaves the last commit and all held ones, complete."""
        for generation in {self.d.m.last, *self.d.m.held}:
            docs = self.d.m.commits[generation]
            searcher = self.d.opened(self.d.d.crash(), generation).searcher()
            assert searcher.count(Bool()) == len(docs), (generation, len(docs))
            for name in ("n", "m"):
                hits = searcher.search(Bool(), limit=EVERY, sort=(name, "asc"))
                wanted = {d.key: d.numbers.get(name) for d in docs}
                got = {h.key: h.value for h in hits}
                wrong = {k for k in got.keys() | wanted.keys() if got.get(k, "gone") != wanted.get(k, "gone")}
                assert not wrong, (generation, name, sorted(wrong)[:5])

    def check_needed(self) -> None:
        """§7 Files: every file is needed, also with held commits."""
        self.d.check_files()


def grown(earlier: Sequence[int] = (700, 400, 100), size: int = 700) -> Series:
    """Three segments, and then many deletions and changes, committed in a few large steps."""
    d = Duo(SMALL, Config(buffer_docs=10**6, max_segments=64))
    for part in range(3):
        for i in range(size):
            fields: dict[str, str | int | list[str]] = {"f": "a b" if i % 7 else "a rare", "n": i, "m": part}
            d.ix.put(f"{part}-{i}", fields)
            d.m.put(f"{part}-{i}", fields)
        d.ix.flush()
    d.commit()
    at = 0
    for step_size in earlier:
        for _ in range(step_size):
            key = f"{at % 3}-{at * 11 % size}"  # a different document nearly every time
            found = d.m.find(key) is not None
            if at % 2 and found:
                assert d.ix.delete(key)
                d.m.delete(key)
            elif found:
                assert d.ix.set_number(key, "n", -at)
                d.m.set_number(key, "n", -at)
            at += 1
        d.commit()
    series = Series(d)
    series.begin()
    return series


def alive(series: Series, pick: int) -> str:
    docs = series.d.m.docs
    return docs[pick * 37 % len(docs)].key


def change(series: Series, i: int) -> None:
    """One small change, of every kind in turn."""
    key = alive(series, i)
    if i % 5 == 0:
        series.delete(key)
    elif i % 5 == 1:
        series.set_number(key, "n", i)
    elif i % 5 == 2:
        series.set_number(key, "m", None)
    elif i % 5 == 3:
        series.set_number(key, "n", i)
        series.set_number(key, "n", i - 1)
    else:
        series.delete(key)
        series.set_number(key, "n", 1)  # gone: returns False and counts for nothing


def series_long() -> None:
    series = grown()
    for i in range(110):
        change(series, i)
        series.commit(check=i % 10 == 9)
    series.check_needed()


def series_growing() -> None:
    series = grown()
    at = 0
    for count in (1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 1, 1, 233, 1):
        for _ in range(count):
            change(series, at)
            at += 1
        series.commit()
    for _ in range(24):
        change(series, at)
        at += 1
        series.commit(check=False)
    series.check_state()
    series.check_needed()


def series_without_changes() -> None:
    # "C*(400 + 200*S)" is all that commits without changes may write.
    series = grown()
    for i in range(30):
        series.d.ix.searcher()
        series.commit(check=i == 29)
    series.delete_where(Term("f", "no such word"))
    series.commit()


def series_with_holds() -> None:
    # §7: "hold() ... keeps that commit until release(generation)."
    series = grown()
    held: list[int] = []
    for i in range(48):
        change(series, i)
        series.commit(check=i % 6 == 5)
        if i in (3, 13, 23):
            series.d.hold()
            held.append(series.d.m.last)
        if i in (29, 37):
            series.d.release(held.pop(0))
    series.check_state()
    series.check_needed()


def series_with_cancels() -> None:
    # "cancel_commit() drops the pending commit": its changes go into the next one, once.
    series = grown()
    for i in range(24):
        change(series, 3 * i)
        series.prepare()
        change(series, 3 * i + 1)
        series.cancel()
        series.check_state()
        change(series, 3 * i + 2)
        if i % 2:
            series.prepare()
            change(series, 100 + i)  # after the capture: the next commit's
            series.publish()
        else:
            series.commit(check=i % 4 == 0)
    series.commit()
    series.check_needed()


def series_with_failures(split: bool) -> None:
    # §1: "Every later call behaves as if the failed one had not been made"
    series = grown()
    for k in itertools.count():
        assert k < 60, "a commit of a few changes never stops writing"
        for i in range(3):
            change(series, 5 * k + i)
        d = series.d
        if split:
            fired = d.d.fired
            d.fail = k
            if not series.prepare():
                assert series.prepare()
            hit = d.d.fired > fired
            fired = d.d.fired
            d.fail = k
            if not series.publish(check=False):
                assert series.publish(check=False)
            hit = hit or d.d.fired > fired
        else:
            fired = d.d.fired
            d.fail = k
            if not series.commit(check=False):
                series.check_state()
                assert series.commit(check=False)
            hit = d.d.fired > fired
        series.check_state()
        if not hit:
            break
    for i in range(20):
        change(series, 900 + i)
        series.commit(check=i == 19)
    series.check_needed()


def series_after_rollback() -> None:
    series = grown()
    for i in range(6):
        change(series, i)
        series.commit(check=False)
    change(series, 6)
    series.d.rollback()
    series.check_state()
    series.restart()  # what was not committed is gone: the next commit begins a series
    for i in range(24):
        change(series, 10 + i)
        series.commit(check=i % 5 == 4)
    series.check_needed()


def series_after_reopen() -> None:
    # §7: what was in files before the Index was opened is not written again.
    series = grown()
    for crash in (True, False, True):
        series.d.reopen(crash=crash)
        series.restart()
        for i in range(24):
            change(series, i + 30 * crash)
            series.commit(check=i % 4 == 0)
        series.check_state()
    series.check_needed()


def series_after_old_generation() -> None:
    # §7: the generation that is opened "becomes the last commit of the new Index".
    series = grown()
    series.d.hold()
    old = series.d.m.last
    for i in range(7):
        change(series, i)
        series.commit(check=False)
    series.d.reopen(old, crash=False)
    series.restart()
    series.check_state()
    for i in range(24):
        change(series, 50 + i)
        series.commit(check=i % 3 == 0)
    series.check_state()
    series.check_needed()


def series_after_other_work() -> None:
    series = grown((500, 300), size=500)
    d = series.d
    d.put("new", {"f": "a", "n": 1})
    d.flush()
    d.merge(d.live_segments()[:2])
    d.commit()  # stores new segments: whatever follows it directly has no bound
    series.begin()
    for i in range(16):
        change(series, i)
        series.commit(check=i % 4 == 0)
    # A segment may go when its last document does (§6): S and n of the bound go with it.
    series.delete_where(Bool(filter=(Range("m", 2, 2),)))
    series.commit()
    for i in range(12):
        change(series, 30 + i)
        series.commit(check=i == 11)
    series.check_needed()


CASES_12: dict[str, Case] = (
    {"plain": files_plain}
    | {name: partial(files_after, steps) for name, steps in FILE_HISTORIES.items()}
    | {"run_before_abort_after_prepare": files_run_before_abort_after_prepare}
    | {f"failed_{name}": partial(files_after_failures, name) for name in ("prepare", "run")}
    | {
        "after_crash": files_after_crash,
        "held": files_held,
        "reopen_drops_holds": files_reopen_drops_holds,
        "no_reads": no_reads,
        "no_writes_run": partial(no_writes, True),
        "commit_one_segment": partial(small_commit, [200], "delete set", False),
        "commit_ten_segments_set": partial(small_commit, [20] * 10, "set", True),
        "commit_many_segments": partial(small_commit, [2] * 20, "delete set", False),
        "not_written_again_flushed": partial(not_written_again, "flushed"),
        "series_long": series_long,
        "series_growing": series_growing,
        "series_without_changes": series_without_changes,
        "series_with_holds": series_with_holds,
        "series_with_cancels": series_with_cancels,
        "series_with_failed_commits": partial(series_with_failures, False),
        "series_with_failed_publishes": partial(series_with_failures, True),
        "series_after_rollback": series_after_rollback,
        "series_after_reopen": series_after_reopen,
        "series_after_old_generation": series_after_old_generation,
        "series_after_other_work": series_after_other_work,
    }
)


@table(CASES_12)
def test_12_files_and_holds(case: Case) -> None:
    case()


# ---------------------------------------------------------------------------------------------------------
# 13: work
#
# §9: indexes of 20 000 documents, in states where work that grows with the number of documents, of
# deleted or changed ones or of ranges goes over the limit. Each corpus is built once and opened from a
# crash copy; a small naive world beside it gives the right answers and S, w, r, x and c.


def work(call: Callable[[], object]) -> int:
    package, fixed = Path(stratum.__file__).parent, {"api.py", "blocks.py", "directory.py"}
    files = {str(path) for path in package.rglob("*.py") if path.name not in fixed}
    count, monitoring = 0, sys.monitoring

    def step(code: CodeType, offset: int) -> object:
        nonlocal count
        if code.co_filename not in files:
            return monitoring.DISABLE
        count += 1
        return None

    monitoring.use_tool_id(4, "work")
    monitoring.register_callback(4, monitoring.events.INSTRUCTION, step)
    gc.collect()
    tracemalloc.start()
    monitoring.set_events(4, monitoring.events.INSTRUCTION)
    try:
        call()
    finally:
        monitoring.set_events(4, 0)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        monitoring.register_callback(4, monitoring.events.INSTRUCTION, None)
        monitoring.free_tool_id(4)
    return count + peak // 32


def within[T](limit: int, call: Callable[[], T], what: str) -> T:
    got: list[T] = []
    used = work(lambda: got.append(call()))
    assert used <= limit, f"work {used}, limit {limit} (§9): {what}"
    return got[0]


@dataclass
class Rec:
    """A stored document: what it holds now and what it held when its segment was made."""

    key: str
    serial: int
    words: list[str]
    numbers: dict[str, int]
    made: dict[str, int]
    live: bool = True
    touched: frozenset[str] = frozenset()  # Number fields set since the segment was made
    k: str = ""

    def size(self) -> int:
        """§9 w: tokens of the indexed values plus the number of values, "numbers included"."""
        return len(self.words) + 1 + 2 * bool(self.k) + len(self.numbers)


class World:
    def __init__(self) -> None:
        self.segments: list[list[Rec]] = []
        self.buffer: list[Rec] = []
        self.live: dict[str, Rec] = {}
        self.serial = 0
        self.log: list[int] = []  # serials deleted, replaced or given a number, in order

    def copy(self) -> World:
        other = World()
        copies = {
            r.serial: Rec(r.key, r.serial, r.words, dict(r.numbers), dict(r.made), r.live, r.touched, r.k)
            for segment in (*self.segments, self.buffer)
            for r in segment
        }
        other.segments = [[copies[r.serial] for r in segment] for segment in self.segments]
        other.buffer = [copies[r.serial] for r in self.buffer]
        other.live = {key: copies[r.serial] for key, r in self.live.items()}
        other.serial, other.log = self.serial, list(self.log)
        return other

    def put(self, key: str, fields: Mapping[str, str | int]) -> None:
        if key in self.live:
            self.delete(key)
        numbers = {k: v for k, v in fields.items() if isinstance(v, int)}
        self.serial += 1
        words = str(fields["f"]).split()
        rec = Rec(key, self.serial, words, numbers, dict(numbers), k=str(fields.get("k", "")))
        self.live[key] = rec
        self.buffer.append(rec)

    def flush(self) -> None:
        stored = [r for r in self.buffer if r.live]
        for rec in stored:
            rec.made, rec.touched = dict(rec.numbers), frozenset()
        if stored:
            self.segments.append(stored)
        self.buffer = []

    def delete(self, key: str) -> None:
        rec = self.live.pop(key)
        rec.live = False
        self.log.append(rec.serial)

    def set_number(self, key: str, name: str, value: int | None) -> None:
        rec = self.live[key]
        numbers = {k: v for k, v in rec.numbers.items() if k != name}
        rec.numbers = numbers if value is None else {**numbers, name: value}
        rec.touched |= {name}
        self.log.append(rec.serial)


@dataclass
class Opened:
    """An Index on a built corpus, the world beside it and the open merges."""

    ix: Index
    d: Directory
    world: World

    def names(self) -> dict[int, str]:
        """The name of each segment, found by its number of stored documents, which no two share."""
        found = {info.docs: info.name for info in self.ix.segments()}
        return {at: found[len(segment)] for at, segment in enumerate(self.world.segments)}

    def segments(self) -> int:
        """§9 S; also that the segments are the ones the limits are computed from."""
        seen = self.ix.segments()
        stored = [(len(s), sum(r.live for r in s)) for s in self.world.segments]
        assert sorted((i.docs, i.live) for i in seen if i.live) == sorted(x for x in stored if x[1])
        return len(seen)

    # setup, not measured

    def drop(self, key: str) -> None:
        assert self.ix.delete(key)
        self.world.delete(key)

    def give(self, key: str, name: str, value: int | None) -> None:
        assert self.ix.set_number(key, name, value)
        self.world.set_number(key, name, value)

    def add(self, key: str, fields: Mapping[str, str | int]) -> None:
        self.ix.put(key, dict(fields))
        self.world.put(key, fields)

    def flush(self) -> None:
        self.ix.flush()
        self.world.flush()

    # measured

    def searcher(self) -> Searcher:
        # "searcher: 2 000 + 500·S"
        return within(2000 + 500 * self.segments(), self.ix.searcher, "searcher()")

    def delete(self, key: str) -> None:
        # "delete, set_number: 12 000 + 500·S + 300·w"
        limit = 12000 + 500 * self.segments() + 300 * self.world.live[key].size()
        assert within(limit, partial(self.ix.delete, key), f"delete({key})") is True
        self.world.delete(key)

    def set_number(self, key: str, name: str, value: int | None) -> None:
        limit = 12000 + 500 * self.segments() + 300 * self.world.live[key].size()
        call = partial(self.ix.set_number, key, name, value)
        assert within(limit, call, f"set_number({key}, {name}, {value})") is True
        self.world.set_number(key, name, value)

    def begin(self, *chosen: int) -> Merging13:
        names = self.names()
        merge = self.ix.begin_merge([names[at] for at in chosen])
        segments = [self.world.segments[at] for at in chosen]
        at_begin = sorted((r for s in segments for r in s if r.live), key=lambda r: r.serial)
        return Merging13(merge, segments, at_begin, len(self.world.log))

    def finish(self, m: Merging13) -> None:
        # "finish_merge: 12 000 + 1 000·S, plus 12 000 + 300·w for every document of the merged segments
        # that was deleted, replaced or given a number since begin_merge"
        inside = {r.serial: r for segment in m.segments for r in segment}
        changed = [inside[s] for s in set(self.world.log[m.since :]) if s in inside]
        limit = 12000 + 1000 * self.segments() + sum(12000 + 300 * r.size() for r in changed)
        within(limit, partial(self.ix.finish_merge, m.merge), f"finish_merge, {len(changed)} changed")
        since = set(self.world.log[m.since :])
        for rec in m.at_begin:
            if rec.serial not in since:
                rec.made, rec.touched = dict(rec.numbers), frozenset()
        self.world.segments = [s for s in self.world.segments if all(s is not old for old in m.segments)]
        if any(r.live for r in m.at_begin):
            self.world.segments.append(m.at_begin)
        self.segments()

    def rollback(self, committed: World) -> None:
        # "rollback: 12 000 + 1 000·S"; S before or after, whichever is more.
        before = len(self.ix.segments())
        self.world = committed.copy()
        limit = 12000 + 1000 * max(before, len(self.world.segments))
        within(limit, self.ix.rollback, "rollback()")
        self.segments()


@dataclass
class Merging13:
    merge: Merge
    segments: list[list[Rec]]
    at_begin: list[Rec]
    since: int  # length of the log at begin_merge


# right answers, counted naively


def term_scores(world: World, term: str) -> tuple[dict[int, float], Callable[[Rec], float]]:
    """§5 for every live match, and the same formula for any stored document (§8 ceilings)."""
    lengths = [len(r.words) for r in world.live.values()]
    n, average = len(lengths), sum(lengths) / len(lengths)
    matches = [(r, r.words.count(term)) for r in world.live.values() if term in r.words]
    idf = math.log(1 + (n - len(matches) + 0.5) / (len(matches) + 0.5))

    def score(rec: Rec) -> float:
        f = rec.words.count(term)
        return idf * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * len(rec.words) / average))

    return {r.serial: score(r) for r, _ in matches}, score


def check_term(
    world: World, searcher: Searcher, term: str, limit: int, after: Hit | None = None, *, segments: int
) -> list[Hit]:
    """search(Term) within "25 000 + 2 000·S + 400·limit + 20 000·r", and its hits."""
    scores, score = term_scores(world, term)
    by_serial = {r.serial: r for r in world.live.values()}
    order = sorted(scores, key=lambda s: (-round(scores[s], 6), s))
    start = 0
    if after is not None:
        start = order.index(world.live[after.key].serial) + 1
    wanted = order[start : start + limit]
    least = round(scores[wanted[-1]], 6) if len(wanted) == limit else None
    r = 0
    last = wanted[-1] if least is not None else None
    for segment in world.segments:
        for at in range(0, len(segment), 16):
            docs = segment[at : at + 16]
            block = [rec for rec in docs if term in rec.words]
            if not block:
                continue
            if least is None or last is None or not any(rec.live for rec in docs):
                r += 1
                continue
            top = max(score(rec) for rec in block)
            # "a ceiling above s + 0.000002, or a ceiling of at least s - 0.000002 and a first document
            # that was inserted before the last hit"
            r += top > least + 0.000002 or (top >= least - 0.000002 and docs[0].serial < last)
    allowed = 25000 + 2000 * segments + 400 * limit + 20000 * r
    what = f"search(Term({term!r}), limit={limit}, after={after and after.key}), r={r}"
    hits = within(allowed, partial(searcher.search, Term("f", term), limit, None, after), what)
    assert [h.key for h in hits] == [by_serial[s].key for s in wanted], what
    for hit, serial in zip(hits, wanted, strict=True):
        assert abs(hit.score - scores[serial]) <= 1.1e-6, (what, hit, scores[serial])
    return hits


def place(numbers: Mapping[str, int], serial: int, name: str, direction: str) -> tuple[bool, int, int]:
    """Where a document comes in a sorted ranking: smaller is earlier."""
    value = numbers.get(name)
    sign = 1 if direction == "asc" else -1
    return (value is None, 0 if value is None else sign * value, serial)


def satisfies(rec: Rec, query: Query) -> bool:
    """Whether a document matches a Term, a Range or Bool()."""
    if isinstance(query, Term):
        return query.text in rec.words
    if isinstance(query, Range):
        value = rec.numbers.get(query.field)
        if value is None or (query.low is not None and value < query.low):
            return False
        return query.high is None or value <= query.high
    return True


def matching_stored(world: World, query: Query) -> int:
    """§9 y."""
    if isinstance(query, Term):
        # "16 times the number of its blocks"
        return 16 * sum(
            any(query.text in rec.words for rec in segment[at : at + 16])
            for segment in world.segments
            for at in range(0, len(segment), 16)
        )
    stored = [rec for segment in world.segments for rec in segment]
    if not isinstance(query, Range):
        return len(stored)
    # "within the limits now or was so when their segment was made"
    found = 0
    for rec in stored:
        made = Rec(rec.key, rec.serial, rec.words, rec.made, rec.made)
        found += satisfies(rec, query) or satisfies(made, query)
    return found


def check_sort(
    world: World,
    searcher: Searcher,
    query: Query,
    sort: tuple[str, str],
    limit: int,
    after: Hit | None = None,
    *,
    segments: int,
) -> list[Hit]:
    """A sorted search within "25 000 + 2 000·S + 1 000·c + 5 000·min(x, y)", and its hits."""
    name, direction = sort

    ranked = sorted(
        (r for r in world.live.values() if satisfies(r, query)),
        key=lambda r: place(r.numbers, r.serial, name, direction),
    )
    start = 0
    if after is not None:
        start = next(i for i, r in enumerate(ranked) if r.key == after.key) + 1
    wanted = ranked[start : start + limit]
    first = None
    if after is not None:
        first = place(world.live[after.key].numbers, world.live[after.key].serial, name, direction)
    last = place(wanted[-1].numbers, wanted[-1].serial, name, direction) if len(wanted) == limit else None
    fields = {name, query.field} if isinstance(query, Range) else {name}
    y = matching_stored(world, query)
    x = c = 0
    for segment in world.segments:
        for rec in segment:
            c += not rec.live or bool(fields & rec.touched)
            # "by their current number or by the one they had when their segment was made"
            x += any(
                (first is None or p > first) and (last is None or p <= last)
                for p in (place(n, rec.serial, name, direction) for n in (rec.numbers, rec.made))
            )
    allowed = 25000 + 2000 * segments + 1000 * c + 5000 * min(x, y)
    what = f"search({query}, limit={limit}, sort={sort}, after={after and after.key}), x={x} y={y} c={c}"
    order: Sort = (name, "asc" if direction == "asc" else "desc")
    hits = within(allowed, partial(searcher.search, query, limit, order, after), what)
    assert [(h.key, h.value) for h in hits] == [(r.key, r.numbers.get(name)) for r in wanted], what
    return hits


# corpora

SIZE = 20_000
WORK_SCHEMA: Schema = {"f": Text(), "n": Number(), "m": Number(), "k": Keyword()}
WORK_CONFIG = Config(buffer_docs=10**6, max_segments=64)
SIZES = (4997, 4999, 5001, 5003)  # no two segments alike
# Twelve strong matches of "hit" with twelve different scores, in three ranges far apart.
STRONG = {at + 3 * j: (6 - j, 8 + at // 1600 % 3 + j) for at in (1600, 11200, 17600) for j in range(4)}
Built = tuple[Directory, World]
CORPORA: dict[str, Built] = {}


# Three matches of "rare", with the greatest numbers there are.
RARE = frozenset(pow(7919, -1, SIZE) * value % SIZE for value in (19_990, 19_995, 19_999))


def plain_fields(i: int) -> dict[str, str | int]:
    f, length = STRONG.get(i, (1, 8))
    words = ["hit"] * f + [f"w{i % 50}"] + ["rare"] * (i in RARE)
    words += ["pad"] * (length - len(words))
    return {"f": " ".join(words), "n": i * 7919 % SIZE, "m": i % 1000, "k": "abc"[i % 3]}


def build(segments: Sequence[int], fields: Callable[[int], Mapping[str, str | int]]) -> Built:
    directory, world = Directory(), World()
    ix = Index.create(directory, WORK_SCHEMA, WORK_CONFIG)
    i = 0
    for size in segments:
        for _ in range(size):
            made = fields(i)
            ix.put(f"k{i}", dict(made))
            world.put(f"k{i}", made)
            i += 1
        ix.flush()
        world.flush()
    ix.commit()
    return directory.crash(), world


def opened(name: str) -> Opened:
    """A new Index on a corpus, which is built on first use."""
    # work() collects garbage before each measurement; what stands before the call need not be looked at.
    gc.unfreeze()
    if name not in CORPORA:
        CORPORA[name] = CORPUS_MAKERS[name]()
    directory, world = CORPORA[name]
    copy = directory.crash()
    made = Opened(Index.open(copy, WORK_SCHEMA, WORK_CONFIG), copy, world.copy())
    gc.collect()
    gc.freeze()
    return made


READERS: dict[str, Opened] = {}


def reading(name: str) -> Opened:
    """An Index that the cases which change nothing share: opening is most of what a case costs."""
    if name not in READERS:
        READERS[name] = opened(name)
    return READERS[name]


def changed_corpus() -> Built:
    """The plain corpus after 8 000 deletes and 8 000 changes of numbers, committed."""
    o = opened("plain")
    for i in range(SIZE):
        if i in STRONG or i in RARE:
            continue
        if i % 5 in (1, 3):
            o.drop(f"k{i}")
        elif i % 5 in (0, 2):
            o.give(f"k{i}", "n", i * 104729 % SIZE)
    o.ix.commit()
    return o.d.crash(), o.world


def average_fields(i: int) -> dict[str, str | int]:
    """A range of long documents makes no difference; two thousand of them decide which match is best."""
    if i == 1600:
        words = ["hit"] * 4 + ["pad"] * 26
    elif i == 14400:
        words = ["hit"] + ["pad"] * 2
    elif 4000 <= i < 6000:
        words = ["far"] * 150
    else:
        words = ["hit"] + ["pad"] * 11
    return {"f": " ".join(words), "n": i}


def mixed_fields(i: int) -> dict[str, str | int]:
    """The plain documents, a third of them without n and every hundredth of 190 tokens."""
    fields = plain_fields(i)
    if i % 100 == 99:
        fields["f"] = "hit" + " pad" * 189
    if not i % 3:
        del fields["n"]
    return fields


CORPUS_MAKERS: dict[str, Callable[[], Built]] = {
    "plain": partial(build, SIZES, plain_fields),
    "flat": partial(build, SIZES, lambda i: {"f": "hit" + " pad" * 7, "n": i, "k": "abc"[i % 3]}),
    "changed": changed_corpus,
    "average": partial(build, (SIZE,), average_fields),
    "mixed": partial(build, SIZES, mixed_fields),
}


# searcher, delete, set_number


def searcher_after_open() -> None:
    o = opened("plain")
    first = o.searcher()
    second = o.searcher()
    assert first.count(Bool()) == second.count(Bool()) == SIZE


def searcher_after_changes() -> None:
    # §9: "whatever else is going on: ... and any number of earlier deletions and changes."
    o = reading("changed")
    searcher = o.searcher()
    assert searcher.get("k1") is None
    got = searcher.get("k5")
    assert got and got["n"] == o.world.live["k5"].numbers["n"]
    o.searcher()


def everything_at_once(o: Opened) -> Merging13:
    """A hold, a pending commit, a merge that has run and another that is open, and searchers."""
    o.ix.hold()
    o.ix.searcher()
    merge = o.begin(0, 1)
    merge.merge.run()
    o.begin(2)
    o.ix.prepare_commit()
    o.ix.searcher()
    return merge


def searcher_between_changes() -> None:
    o = opened("changed")
    everything_at_once(o)
    kept = []
    for key in ("k4999", "k9999", "k19999", "k15004", "k5004"):
        o.drop(key)
        kept.append(o.searcher())
        o.give(f"k{int(key[1:]) - 10}", "m", 7)
        kept.append(o.searcher())
    # §8: each is a picture: the first still has what was deleted after it was opened.
    assert kept[0].get("k9999") is not None and kept[-1].get("k9999") is None
    assert kept[-1].get("k5004") is None and kept[-1].count(Bool()) == len(o.world.live)


def delete_after_open() -> None:
    o = opened("plain")
    for key in ("k19999", "k14999", "k9999", "k19998"):
        o.delete(key)
    o.set_number("k19997", "n", 5)
    searcher = o.ix.searcher()
    assert searcher.get("k19999") is None
    assert searcher.count(Bool()) == SIZE - 4


def delete_amid_everything() -> None:
    # §9: "open searchers, open merges, a pending commit, held generations"
    o = opened("changed")
    everything_at_once(o)
    searchers = []
    for i, key in enumerate(("k4999", "k9994", "k14994", "k19994")):
        searchers.append(o.ix.searcher())
        o.delete(key)
        searchers.append(o.ix.searcher())
        o.set_number(f"k{15004 + 5 * i}", "n", -i)
        searchers.append(o.ix.searcher())
        # the delete in front of a replacement; the put itself has no limit
        o.delete(f"k{19989 - 5 * i}")
        o.add(f"k{19989 - 5 * i}", {"f": "new words", "n": i})
        o.flush()
    assert searchers[0].get("k4999") is not None and searchers[1].get("k4999") is None
    assert o.ix.searcher().count(Bool()) == len(o.world.live)


def number_again_and_again() -> None:
    o = opened("changed")
    searchers = [o.ix.searcher()]
    key = "k19995"
    start = o.world.live[key].numbers["n"]
    for value in (1, 2, start, None, 3, 3, None, start):
        o.set_number(key, "n", value)
        searchers.append(o.ix.searcher())
    values = [(s.get(key) or {}).get("n") for s in searchers]
    assert values == [start, 1, 2, start, None, 3, 3, None, start]


def delete_large_documents() -> None:
    # "300·w": the limit grows with the size of the document and with nothing else.
    o = opened("mixed")
    o.ix.searcher()
    for key in ("k19999", "k14999", "k19998"):
        o.set_number(key, "n", 1)
        o.delete(key)
    assert o.ix.searcher().count(Bool()) == SIZE - 3


def delete_many_terms() -> None:
    # "300·w", and "synonyms do not add to" w: long documents of different words with three synonyms each
    vocabulary = [f"w{i}" for i in range(4000)]
    table = {word: tuple(f"{word}s{j}" for j in range(3)) for word in vocabulary}
    ix = Index.create(Directory(), {"f": Text(synonyms=table), "n": Number()}, Config(buffer_docs=10**6))
    rng = random.Random(5)
    for i in range(300):
        ix.put(f"k{i}", {"f": " ".join(rng.sample(vocabulary, 6)), "n": i})
    for size in (50, 200, 2000):
        for copy in range(2):
            ix.put(f"long{size}-{copy}", {"f": " ".join(rng.sample(vocabulary, size)), "n": 1})
    ix.flush()
    for copy in range(2):
        for size in (50, 200, 2000):
            key = f"long{size}-{copy}"
            seen = ix.searcher()
            within(12_500 + 300 * (size + 2), partial(ix.delete, key), f"delete, {size} words, 3 synonyms each")
            assert seen.get(key) and ix.searcher().get(key) is None
    # The statistics are those of an index that never had the long documents.
    fresh = Index.create(Directory(), {"f": Text(synonyms=table), "n": Number()})
    rng = random.Random(5)
    for i in range(300):
        fresh.put(f"k{i}", {"f": " ".join(rng.sample(vocabulary, 6)), "n": i})
    for term in ("w7", "w11s2", "w4000"):
        assert ix.searcher().search(Term("f", term)) == fresh.searcher().search(Term("f", term))


# finish_merge and rollback


def merged_right(o: Opened) -> None:
    searcher = o.ix.searcher()
    assert searcher.count(Bool()) == len(o.world.live)
    scores, _ = term_scores(o.world, "w7")
    assert searcher.count(Term("f", "w7")) == len(scores)


def finish_clean() -> None:
    o = opened("plain")
    merge = o.begin(0, 1, 2, 3)
    merge.merge.run()
    o.finish(merge)
    merged_right(o)


def finish_ten_changes() -> None:
    o = opened("plain")
    merge = o.begin(0, 1, 2, 3)
    start = o.world.live["k30"].numbers["n"]
    o.drop("k10")
    o.drop("k19980")
    o.add("k20", {"f": "replaced", "n": 1})
    o.flush()
    o.give("k30", "n", 99)
    merge.merge.run()
    o.give("k30", "n", start)
    o.give("k40", "n", None)
    o.give("k19970", "m", 5)
    o.drop("k19970")
    o.drop("k50")
    o.drop("k19960")
    o.finish(merge)
    merged_right(o)
    got = o.ix.searcher().get("k30")
    assert got and got["n"] == start


def finish_after_old_changes() -> None:
    # Deleted and renumbered before begin_merge: none of that is to be paid for again.
    o = opened("changed")
    merge = o.begin(0, 1, 2, 3)
    merge.merge.run()
    o.drop("k4999")
    o.give("k19999", "n", 3)
    o.finish(merge)
    merged_right(o)
    got = o.ix.searcher().get("k5")
    assert got and got["n"] == o.world.live["k5"].numbers["n"]


def finish_one_after_another() -> None:
    o = opened("changed")
    first = o.begin(0, 1)
    second = o.begin(2, 3)
    first.merge.run()
    second.merge.run()
    o.drop("k19999")
    o.finish(first)
    o.finish(second)
    again = o.begin(0, 1)
    again.merge.run()
    o.give("k4999", "n", 1)
    o.finish(again)
    merged_right(o)


def changes(o: Opened) -> None:
    for i in range(0, 3000):
        o.drop(f"k{i * 5 + 4}") if f"k{i * 5 + 4}" in o.world.live else None
        o.give(f"k{i * 5 + 2}", "n", -i) if f"k{i * 5 + 2}" in o.world.live else None
    for i in range(100):
        o.add(f"new{i}", {"f": "hit new", "n": i})
    o.flush()


def rolled_back(o: Opened, committed: World) -> None:
    searcher = o.ix.searcher()
    assert searcher.count(Bool()) == len(committed.live)
    assert searcher.get("new0") is None
    for key in ("k4", "k2", "k19999"):
        got, rec = searcher.get(key), committed.live.get(key)
        assert (got and got.get("n")) == (rec and rec.numbers.get("n")), key


def rollback_amid_everything() -> None:
    # After 16 000 earlier changes, with all that can be open at once, and then again with nothing to undo.
    o = opened("changed")
    committed = o.world.copy()
    o.ix.hold()
    merge = o.begin(0, 1)
    merge.merge.run()
    o.begin(2)
    changes(o)
    o.ix.prepare_commit()
    o.drop("k19999")
    o.rollback(committed)
    with pytest.raises(MergeError):
        o.ix.finish_merge(merge.merge)
    with pytest.raises(CommitError):
        o.ix.publish()
    o.rollback(committed)
    changes(o)
    o.rollback(committed)
    rolled_back(o, committed)


# search(Term)


def term_few_high() -> None:
    o = reading("plain")
    for limit in (1, 3, 10):
        check_term(o.world, o.ix.searcher(), "hit", limit, segments=o.segments())


def term_dead_ranges() -> None:
    # "r is the number of ranges ... which either have no live document or have a ceiling of at least s"
    o = opened("plain")
    for i in range(3200, 3200 + 16 * 3):
        o.drop(f"k{i}")
    o.flush()
    check_term(o.world, o.ix.searcher(), "hit", 3, segments=o.segments())


def term_after_many_deletes() -> None:
    o = reading("changed")
    searcher = o.ix.searcher()
    check_term(o.world, searcher, "hit", 1, segments=o.segments())
    check_term(o.world, searcher, "hit", 5, segments=o.segments())


def term_average_changes() -> None:
    # §5: A follows the deletes, and with it the ceiling of every range.
    o = opened("average")
    before = o.ix.searcher()
    was = o.world.copy()
    assert [h.key for h in check_term(o.world, before, "hit", 1, segments=1)] == ["k1600"]
    for i in range(4000, 6000):
        o.drop(f"k{i}")
    after = o.ix.searcher()
    assert [h.key for h in check_term(o.world, after, "hit", 1, segments=1)] == ["k14400"]
    check_term(was, before, "hit", 2, segments=1)


def term_pages() -> None:
    o = reading("plain")
    searcher = o.ix.searcher()
    after = None
    for _ in range(3):
        after = check_term(o.world, searcher, "hit", 4, after, segments=o.segments())[-1]


# sorted search


def sort_both_directions() -> None:
    o = reading("plain")
    searcher = o.ix.searcher()
    for direction in ("asc", "desc"):
        for limit in (1, 10):
            check_sort(o.world, searcher, Bool(), ("n", direction), limit, segments=o.segments())


def sort_many_ties() -> None:
    o = reading("plain")
    searcher = o.ix.searcher()
    for direction in ("asc", "desc"):
        after = None
        for _ in range(3):
            hits = check_sort(o.world, searcher, Bool(), ("m", direction), 10, after, segments=o.segments())
            after = hits[-1]


def sort_deep_after() -> None:
    # "that come behind after": not those in front of it.
    o = reading("plain")
    searcher = o.ix.searcher()
    for order in (("n", "asc"), ("n", "desc")):
        sort: Sort = ("n", "asc" if order[1] == "asc" else "desc")
        after = searcher.search(Bool(), 19_000, sort)[-1]
        check_sort(o.world, searcher, Bool(), order, 10, after, segments=o.segments())


def sort_missing_values() -> None:
    o = reading("mixed")
    searcher = o.ix.searcher()
    numbered = sum("n" in r.numbers for r in o.world.live.values())
    for direction in ("asc", "desc"):
        order: Sort = ("n", "asc" if direction == "asc" else "desc")
        for skip in (numbered - 3, 18_000):
            after = searcher.search(Bool(), skip, order)[-1]
            check_sort(o.world, searcher, Bool(), order, 10, after, segments=o.segments())


def sort_after_updates() -> None:
    o = opened("plain")
    for i in range(10):
        o.give(f"k{19000 + i}", "n", -1 - i if i % 2 else 10**6 + i)
        o.drop(f"k{100 + i}")
    searcher = o.ix.searcher()
    for direction in ("asc", "desc"):
        check_sort(o.world, searcher, Bool(), ("n", direction), 10, segments=o.segments())


def sort_filtered() -> None:
    o = reading("plain")
    searcher = o.ix.searcher()
    for query in (Range("m", 1, 1), Term("f", "hit"), Range("n", 0, None)):
        for direction in ("asc", "desc"):
            check_sort(o.world, searcher, query, ("n", direction), 5, segments=o.segments())
    check_sort(o.world, searcher, Term("f", "hit"), ("m", "asc"), 5, segments=o.segments())


# phrases


def phrase_grows_linearly(unit: str, phrase: str, slop: int) -> None:
    # "Work on a phrase grows no faster than in proportion to the number of positions of its terms"
    query = Phrase("f", phrase, slop)

    def holding(repeats: int) -> Searcher:
        ix = Index.create(Directory(), WORK_SCHEMA)
        ix.put("k", {"f": unit * repeats})
        return ix.searcher()

    # Time first: it also shows what work() does not see, such as a long loop inside one instruction.
    searcher = holding(30_000 // len(unit.split()))
    started = time.perf_counter()
    matches = searcher.count(query)
    spent = time.perf_counter() - started
    assert spent < 10, f"{spent:.1f} s for 30 000 positions: {phrase!r}"
    assert matches == (phrase != "b a")
    used = [work(partial(holding(repeats).count, query)) for repeats in (100, 800)]
    # Eight times the positions: at most eight times the work, and half as much again for noise.
    assert used[1] <= 12 * used[0] + 20000, f"work {used[0]} for n positions, {used[1]} for 8n: {phrase!r}"


# counts, sorted heads and ties (the y, x and r of the table)


def check_count(world: World, searcher: Searcher, query: Term | Range, *, segments: int) -> None:
    """count and facet within "25 000 + 2 000·S + 1 000·c + 5 000·y"."""
    matches = [r for r in world.live.values() if satisfies(r, query)]
    fields = {query.field} if isinstance(query, Range) else set()
    c = sum(not r.live or bool(fields & r.touched) for segment in world.segments for r in segment)
    y = matching_stored(world, query)
    allowed = 25000 + 2000 * segments + 1000 * c + 5000 * y
    what = f"count({query}), c={c} y={y}"
    assert within(allowed, partial(searcher.count, query), what) == len(matches), what
    what = f"facet('k', {query}), c={c} y={y}"
    wanted = dict(collections.Counter(r.k for r in matches if r.k))
    assert within(allowed, partial(searcher.facet, "k", query), what) == wanted, what


def same_scores_from_the_top() -> None:
    # Every match scores alike: "a first document that was inserted before the last hit" is what counts.
    o = reading("flat")
    for limit in (1, 10):
        check_term(o.world, o.ix.searcher(), "hit", limit, segments=o.segments())


def same_scores_page_by_page() -> None:
    o = reading("flat")
    searcher = o.ix.searcher()
    after = None
    for limit in (1, 10, 10, 1):
        after = check_term(o.world, searcher, "hit", limit, after, segments=o.segments())[-1]


def same_scores_after_deletes() -> None:
    # Ranges without a live document still count; those behind the last hit do not.
    o = opened("flat")
    for i in range(0, 48):
        o.drop(f"k{i}")
    for i in range(10_000, 10_016):
        o.drop(f"k{i}")
    searcher = o.ix.searcher()
    for limit in (1, 10):
        check_term(o.world, searcher, "hit", limit, segments=o.segments())


def rare_term_late_in_the_sort() -> None:
    # y is far below x: the three matches have the greatest numbers.
    o = reading("plain")
    searcher = o.ix.searcher()
    for limit in (1, 3, 10):
        check_sort(o.world, searcher, Term("f", "rare"), ("n", "asc"), limit, segments=o.segments())


def common_term_early_in_the_sort() -> None:
    # x is far below y: nearly every document matches.
    o = reading("plain")
    searcher = o.ix.searcher()
    for direction in ("asc", "desc"):
        check_sort(o.world, searcher, Term("f", "pad"), ("n", direction), 10, segments=o.segments())


def narrow_range_sorted_by_another() -> None:
    o = reading("plain")
    searcher = o.ix.searcher()
    for direction in ("asc", "desc"):
        after = None
        for _ in range(2):
            hits = check_sort(
                o.world, searcher, Range("m", 7, 7), ("n", direction), 5, after, segments=o.segments()
            )
            after = hits[-1]


def narrow_range_sorted_by_its_field() -> None:
    o = reading("plain")
    searcher = o.ix.searcher()
    for direction in ("asc", "desc"):
        check_sort(o.world, searcher, Range("n", 500, 520), ("n", direction), 10, segments=o.segments())
    check_sort(o.world, searcher, Range("m", 998, 999), ("m", "asc"), 10, segments=o.segments())


def narrow_range_counted() -> None:
    o = reading("plain")
    searcher = o.ix.searcher()
    for query in (Range("m", 7, 7), Range("n", 100, 120)):
        check_count(o.world, searcher, query, segments=o.segments())


def narrow_range_counted_after_changes() -> None:
    # c: deleted, or set_number called for the field of the Range. Six thousand changes of n are neither.
    o = opened("plain")
    for i in range(0, 18_000, 3):
        o.give(f"k{i}", "n", i)
    for i in range(100):
        o.drop(f"k{i * 151 + 1}")
    for i in range(20):
        o.give(f"k{i * 977 + 2}", "m", 7)
    searcher = o.ix.searcher()
    check_count(o.world, searcher, Range("m", 7, 7), segments=o.segments())
    check_sort(o.world, searcher, Range("m", 7, 7), ("m", "asc"), 5, segments=o.segments())


def rare_term_counted() -> None:
    o = opened("plain")
    searcher = o.ix.searcher()
    check_count(o.world, searcher, Term("f", "rare"), segments=o.segments())
    o.drop(f"k{min(RARE)}")
    check_count(o.world, o.ix.searcher(), Term("f", "rare"), segments=o.segments())


def delete_long_documents_with_synonyms() -> None:
    # §9: w counts tokens and values, not the synonyms the terms come with.
    words_of = [f"w{i}" for i in range(400)]
    schema: Schema = {"f": Text(synonyms={w: (w + "x", w + "y", w + "z") for w in words_of}), "n": Number()}
    directory = Directory()
    ix = Index.create(directory, schema, WORK_CONFIG)
    rng = random.Random(5)
    for i in range(300):
        ix.put(f"short{i}", {"f": "w1 w2", "n": i})
    for i in range(24):
        ix.put(f"long{i}", {"f": " ".join(rng.choice(words_of) for _ in range(2000)), "n": i})
    ix.flush()
    ix.commit()
    ix = Index.open(directory.crash(), schema, WORK_CONFIG)
    count = 324
    for key, call in (("long23", "set"), ("long23", "delete"), ("long11", "delete"), ("long0", "set")):
        size = 2000 + 1 + 1
        allowed = 12000 + 500 * len(ix.segments()) + 300 * size
        if call == "set":
            assert within(allowed, partial(ix.set_number, key, "n", -1), f"set_number({key})") is True
        else:
            assert within(allowed, partial(ix.delete, key), f"delete({key}), w={size}") is True
            count -= 1
    searcher = ix.searcher()
    assert searcher.count(Bool()) == count and searcher.get("long23") is None
    assert searcher.count(Term("f", "w5z")) == searcher.count(Term("f", "w5")) > 0


# prepare_commit and publish over a series


def series_of_small_commits() -> None:
    """§9 prepare_commit and publish, "for all commits of a series ... together: C*(20 000 + 3 000*S +
    2 000*F) + 600*D*(1 + log2(1 + n)) + 150*n, where F is the greatest number of files that the
    directory had". The series begins with the first commit after open."""
    o = opened("changed")
    o.ix.hold()
    searchers = [o.ix.searcher()]
    keys = list(o.world.live)
    files = len(o.d.names())
    s, n = o.segments(), sum(info.docs for info in o.ix.segments())  # the greatest since the commit before
    used = changes = 0
    for commit in range(1, 33):
        # One change somewhere else each time, sometimes none, once a few through delete_where.
        key = keys[-1 - commit * 397 % len(keys)]
        if commit == 20:
            gone = [r.key for r in o.world.live.values() if "rare" in r.words]
            assert o.ix.delete_where(Term("f", "rare")) == len(gone)
            for lost in gone:
                o.world.delete(lost)
            changes += len(gone)
        elif commit % 8 == 0 or key not in o.world.live:
            searchers.append(o.ix.searcher())
        elif commit % 2:
            o.drop(key)
            changes += 1
        else:
            o.give(key, "n", commit)
            changes += 1
        used += work(o.ix.prepare_commit)
        files = max(files, len(o.d.names()))
        used += work(o.ix.publish)
        files = max(files, len(o.d.names()))
        allowed = commit * (20000 + 3000 * s + 2000 * files)
        allowed += int(600 * changes * (1 + math.log2(1 + n))) + 150 * n
        assert (
            used <= allowed
        ), f"{commit} commits of a series took {used} units, limit {allowed} (§9): D={changes}, S={s}"
    searcher = Index.open(o.d.crash(), WORK_SCHEMA, WORK_CONFIG).searcher()
    assert searcher.count(Bool()) == len(o.world.live)
    for rec in [r for r in o.world.live.values() if "n" in r.touched][-20:]:
        got = searcher.get(rec.key)
        assert got and got.get("n") == rec.numbers.get("n"), rec.key
    assert searchers[0].count(Bool()) == len(keys)


CASES_13: dict[str, Case] = {
    "searcher_after_open": searcher_after_open,
    "searcher_after_changes": searcher_after_changes,
    "searcher_between_changes": searcher_between_changes,
    "delete_after_open": delete_after_open,
    "delete_amid_everything": delete_amid_everything,
    "set_number_again_and_again": number_again_and_again,
    "delete_large_documents": delete_large_documents,
    "delete_many_terms": delete_many_terms,
    "finish_clean": finish_clean,
    "finish_ten_changes": finish_ten_changes,
    "finish_after_old_changes": finish_after_old_changes,
    "finish_one_after_another": finish_one_after_another,
    "rollback_amid_everything": rollback_amid_everything,
    "term_few_high": term_few_high,
    "term_dead_ranges": term_dead_ranges,
    "term_after_many_deletes": term_after_many_deletes,
    "term_average_changes": term_average_changes,
    "term_pages": term_pages,
    "sort_both_directions": sort_both_directions,
    "sort_many_ties": sort_many_ties,
    "sort_deep_after": sort_deep_after,
    "sort_missing_values": sort_missing_values,
    "sort_after_updates": sort_after_updates,
    "sort_filtered": sort_filtered,
    "same_scores_top": same_scores_from_the_top,
    "same_scores_pages": same_scores_page_by_page,
    "same_scores_deletes": same_scores_after_deletes,
    "rare_late_in_sort": rare_term_late_in_the_sort,
    "common_early_in_sort": common_term_early_in_the_sort,
    "narrow_range_other_sort": narrow_range_sorted_by_another,
    "narrow_range_same_sort": narrow_range_sorted_by_its_field,
    "narrow_range_count": narrow_range_counted,
    "narrow_range_count_changes": narrow_range_counted_after_changes,
    "rare_term_count": rare_term_counted,
    "delete_long_with_synonyms": delete_long_documents_with_synonyms,
    "series_of_small_commits": series_of_small_commits,
}
CASES_13 |= {
    f"phrase_{name}": partial(phrase_grows_linearly, unit, phrase, slop)
    for name, unit, phrase, slop in (
        ("cycle", "a b c ", "a b c", 0),
        ("same_term", "a ", "a a a", 0),
        ("sloppy", "a ", "a a", 2),
        ("never", "a ", "b a", 0),
    )
}


@table(CASES_13)
def test_13_work(case: Case) -> None:
    try:
        case()
    finally:
        gc.unfreeze()


# ---------------------------------------------------------------------------------------------------------
# 14: decoded blocks
#
# Each case builds segments of several ranges of 16 documents and asks little of them. Every call is held
# to its limit by Duo and Metered; `ask` also makes sure that the answer is right and that decoding every
# block of the query would have broken the limit, so that the case can tell.

BLOCKS: Schema = {"f": Text(), "k": Keyword(), "n": Number(), "m": Number()}


def words(length: int = 10, **counts: int) -> str:
    """A text of ``length`` tokens: each word as often as told, the rest padding."""
    out = [word for word, count in counts.items() for _ in range(count)]
    return " ".join(out + ["pad"] * (length - len(out)))


def ranged(count: int, make: Callable[[int, int], Fields]) -> list[Fields]:
    """``count`` ranges of documents; ``make(r, i)`` is document i of range r."""
    return [make(r, i) for r in range(count) for i in range(16)]


def built(*segments: Sequence[Fields], config: Config | None = None) -> Duo:
    """One segment per list; the key of document i of range r of segment s is "s.r.i"."""
    d = Duo(BLOCKS, config, track=True)
    for at, documents in enumerate(segments):
        for number, fields in enumerate(documents):
            d.put(f"{at}.{number // 16}.{number % 16}", fields)
        d.flush()
    return d


def cold(d: Duo) -> None:
    """A new Index that has decoded nothing yet. §8: "the limits hold for the first call after open"."""
    d.commit()
    d.reopen()


def picture_of(d: Duo) -> tuple[Metered, Snapshot]:
    # §6: searcher() may leave the buffer as it is, and §8 limits only searchers opened when it was empty.
    d.flush()
    opened = d.searcher()
    assert opened
    searcher, snap = opened
    assert isinstance(searcher, Metered)
    assert searcher.choices, "the segments after these calls cannot be told"
    return searcher, snap


def ask(
    d: Duo,
    query: Query,
    limit: int = 10,
    sort: Sort | None = None,
    after: Hit | None = None,
    *,
    of: tuple[Metered, Snapshot] | None = None,
    tight: bool = True,
) -> list[Hit]:
    """§5 and §8 for one search."""
    searcher, snap = of or picture_of(d)
    hits = searcher.search(query, limit, sort, after)
    ranking = snap.ranking(query, sort)
    start = 0 if after is None else next(i for i, h in enumerate(ranking) if h.key == after.key) + 1
    wanted = ranking[start : start + limit]
    assert [(h.key, h.value) for h in hits] == [(h.key, h.value) for h in wanted], (query, sort, hits)
    for got, expected in zip(hits, wanted, strict=True):
        assert abs(got.score - expected.score) <= 1.1e-6, (query, got, expected)
    if tight:
        assert searcher.choices and searcher.allowed is not None
        everything = min(block_total(snap.schema, segments, query) for segments in searcher.choices)
        assert searcher.allowed < everything, "this case would not notice a search that decodes everything"
    return hits


def scan(d: Duo, query: Query, *, tight: bool = True) -> None:
    """§8 count and facet."""
    searcher, snap = picture_of(d)
    assert searcher.count(query) == snap.count(query), query
    if tight:
        assert searcher.choices and searcher.allowed is not None
        everything = min(block_total(snap.schema, segments, query) for segments in searcher.choices)
        assert searcher.allowed < everything, "this case would not notice a count that decodes everything"
    assert searcher.facet("k", query) == snap.facet("k", query), query


HIT, GOLD = Term("f", "hit"), Term("f", "gold")


def one_strong(r: int, i: int) -> Fields:
    """Every range has one weak match; range 6 has the strong one, ranges 0 to 3 had better ones."""
    if i == 0:
        return {"f": words(hit=8 if r == 6 else 4 if r < 4 else 1), "k": "a", "n": r}
    return {"f": words(hit=1 if i == 1 else 0), "k": "b", "n": r}


def quiet_calls() -> None:
    # §8: "of every other method, Index.open, delete, get, searcher and the commit calls included: not at all"
    def make(r: int, i: int) -> Fields:
        return {"f": words(hit=i % 3, gold=r % 2), "k": "a", "n": i}

    d = built(ranged(3, make), ranged(2, make), config=Config(max_segments=8))
    for i in range(0, 16, 3):
        d.delete(f"0.1.{i}")
    d.set_number("0.0.1", "n", 99)
    d.set_number("1.0.1", "n", None)
    d.put("0.0.2", {"f": words(hit=2)})
    d.put("new", {"f": words(gold=1)})
    searcher, snap = picture_of(d)
    for doc_ in snap.docs:
        assert searcher.get(doc_.key) == snap.get(doc_.key)
    d.raises(QueryError, partial(d.ix.delete_where, Bool(must=(HIT, Term("nope", "x")))))
    names = d.live_segments()
    first = d.begin(names[:2])
    assert first
    d.abort(first)
    second = d.begin(names[:2])
    assert second
    d.run(second)
    d.delete("0.2.0")
    d.finish(second)
    d.prepare()
    d.publish()
    d.prepare()
    d.cancel()
    d.hold()
    d.commit()
    d.release(min(d.m.held))
    d.delete("0.2.1")
    d.rollback()
    d.flush()
    cold(d)
    searcher, snap = picture_of(d)
    for doc_ in snap.docs:
        assert searcher.get(doc_.key) == snap.get(doc_.key)


def after_deletes(reopened: bool) -> None:
    # §8: "That is enough to follow the rules"; delete decodes nothing and the next search no more than
    # its blocks, though the statistics have changed.
    d = built(ranged(8, one_strong))
    for r in range(4):
        d.delete(f"0.{r}.0")
    for i in range(2, 12):
        d.delete(f"0.4.{i}")
        d.delete(f"0.7.{i}")
    if reopened:
        cold(d)
    assert [h.key for h in ask(d, HIT, 1)] == ["0.6.0"]


def merged_with_deletes() -> None:
    # §6: the new segment "stores exactly the documents that were live in them at begin_merge"; §8 numbers
    # them anew, and those deleted while the merge was open stay stored.
    def make(r: int, i: int) -> Fields:
        return {"f": words(hit=6 if (r, i) == (1, 9) else int(i == 3), gold=int(r == 2 and i == 5)), "k": "a"}

    d = built(ranged(4, make), ranged(4, make))
    for i in range(10):
        d.delete(f"0.0.{i}")
    o = d.begin(d.live_segments())
    assert o
    d.delete("1.1.9")
    d.run(o)
    for i in range(16):
        d.delete(f"1.3.{i}")
    d.finish(o)
    ask(d, HIT, 1)
    ask(d, GOLD, 5, tight=False)
    scan(d, Bool(must=(HIT, GOLD)))


def after_rollback() -> None:
    d = built(ranged(8, one_strong))
    d.commit()
    for r in (4, 5, 6, 7):
        for i in range(16):
            d.delete(f"0.{r}.{i}")
    d.rollback()
    assert [h.key for h in ask(d, HIT, 1)] == ["0.6.0"]


def deletes_after_prepare() -> None:
    # §7: "Later calls do not change what it captured."
    d = built(ranged(8, one_strong))
    d.prepare()
    d.delete("0.6.0")
    d.publish()
    assert [h.key for h in ask(d, HIT, 1)] == ["0.0.0"]
    d.reopen()
    assert [h.key for h in ask(d, HIT, 1)] == ["0.6.0"]


def old_searcher() -> None:
    # §8: the ceiling is taken "with the statistics of the searcher", old or new.
    d = built(ranged(8, one_strong))
    cold(d)
    old = picture_of(d)
    d.delete("0.6.0")
    for r in range(4):
        d.delete(f"0.{r}.0")
    new = picture_of(d)
    assert [h.key for h in ask(d, HIT, 1, of=old)] == ["0.6.0"]
    ask(d, HIT, 1, of=new, tight=False)
    ask(d, HIT, 2, of=old)


def frequency_and_length_apart() -> None:
    # §8: the ceiling is over "all documents stored in the range that have the term": a long document with
    # many hits and a short one with few do not make a short one with many.
    def make(r: int, i: int) -> Fields:
        if r < 6:
            return {"f": words(60, hit=6) if i == 0 else words(2, hit=1) if i == 1 else words()}
        return {"f": words(4, hit=3) if i == 0 else words()}

    d = built(ranged(7, make))
    assert [h.key for h in ask(d, HIT, 1)] == ["0.6.0"]


def average_moves_the_best() -> None:
    # §5: A is taken over the state, so what was the best document need not stay it.
    def near(r: int, i: int) -> Fields:
        if i:
            return {"f": words(3)}
        return {"f": words(30, hit=3) if r == 0 else words(3, hit=1) if r == 2 else words(30, hit=1)}

    d = built(ranged(4, near))
    cold(d)
    assert [h.key for h in ask(d, HIT, 1)] == ["0.2.0"]
    for i, fields in enumerate(ranged(4, lambda r, i: {"f": words(200)})):
        d.put(f"long{i}", fields)
    d.flush()
    cold(d)
    assert [h.key for h in ask(d, HIT, 1)] == ["0.0.0"]


def deleted_in_ceiling() -> None:
    # §8: "over all documents stored in the range that have the term, deleted or not"
    d = built(
        ranged(6, lambda r, i: {"f": words(hit=8 if (r, i) == (3, 0) else 4 if (r, i) == (5, 0) else 1)})
    )
    d.delete("0.3.0")
    cold(d)
    assert [h.key for h in ask(d, HIT, 1)] == ["0.5.0"]


def best_segment_last(limit: int) -> None:
    # §8: a range is decoded only if its ceiling reaches the last score, whichever segment comes first.
    def segment(strong: Mapping[tuple[int, int], int]) -> list[Fields]:
        return ranged(2, lambda r, i: {"f": words(12, hit=strong.get((r, i), int(i == 0)))})

    d = built(segment({}), segment({}), segment({(0, 4): 5}), segment({(1, 7): 7}))
    assert [h.key for h in ask(d, HIT, limit)] == ["3.1.7", "2.0.4"][:limit]


def limit_ten() -> None:
    def make(r: int, i: int) -> Fields:
        if r in (4, 9) and i < 5:
            return {"f": words(12, hit=4 + i)}
        return {"f": words(12, hit=int(i == 0))}

    d = built(ranged(12, make))
    assert len(ask(d, HIT, 10)) == 10


def pages() -> None:
    # §5: "With after ... the result starts behind that hit."; §8 allows what reaches the last of the page.
    d = built(ranged(8, lambda r, i: {"f": words(12, hit=8 - r if i == r else 0)}))
    cold(d)
    of = picture_of(d)
    after = None
    for page in range(4):
        hits = ask(d, HIT, 2, after=after, of=of, tight=page < 3)
        assert [h.key for h in hits] == [f"0.{r}.{r}" for r in (2 * page, 2 * page + 1)]
        after = hits[-1]


def ties_at_the_end() -> None:
    # §5: "equal scores in insertion order"; §8: ranges below the tie are not to be decoded.
    def make(r: int, i: int) -> Fields:
        if r == 0:
            return {"f": words(5, hit=1)}
        if (r, i) == (3, 1):
            return {"f": words(5, hit=4)}
        return {"f": words(20, hit=int(i == 0))}

    d = built(ranged(6, make))
    cold(d)
    of = picture_of(d)
    hits = ask(d, HIT, 4, of=of)
    assert [h.key for h in hits] == ["0.3.1", "0.0.0", "0.0.1", "0.0.2"]
    ask(d, HIT, 4, after=hits[-1], of=of)


def fewer_than_limit() -> None:
    # §8: "otherwise the ceiling does not matter", but a range where the query cannot match stays shut.
    d = built(ranged(10, lambda r, i: {"f": words(hit=1, gold=int(r in (2, 7) and i == 3))}))
    assert len(ask(d, Bool(must=(GOLD,), should=(HIT,)), 10)) == 2


def should_in_part() -> None:
    # §8: the ceiling of a Bool adds only the should queries that "can match there".
    d = built(ranged(8, lambda r, i: {"f": words(hit=int(i < 8), gold=int((r, i) == (3, 1)))}))
    assert [h.key for h in ask(d, Bool(should=(HIT, GOLD)), 1)] == ["0.3.1"]


def must_and_should() -> None:
    def make(r: int, i: int) -> Fields:
        hit = int(r < 4 and i < 8)
        gold = int((r, i) in ((2, 0), (3, 12)) or (r >= 4 and i < 2))
        return {"f": words(hit=hit, gold=gold)}

    d = built(ranged(6, make))
    cold(d)
    query = Bool(must=(HIT,), should=(GOLD,))
    assert [h.key for h in ask(d, query, 1)] == ["0.2.0"]
    scan(d, query)


def nested_bool() -> None:
    def make(r: int, i: int) -> Fields:
        return {
            "f": words(hit=int(r < 3 and i < 6), bee=int(r in (3, 4) and i < 6), gold=int(r == 4 and i == 2))
        }

    d = built(ranged(7, make))
    inner = Bool(should=(HIT, Term("f", "bee")))
    assert [h.key for h in ask(d, Bool(must=(inner,), should=(Bool(must=(GOLD,)),)), 1)] == ["0.4.2"]


def filter_adds_nothing() -> None:
    # §8: the ceiling of a Bool is over must and should only; a filter still has to be able to match.
    def make(r: int, i: int) -> Fields:
        if i == 0 and r < 5:
            return {"f": words(12, hit=1, gold=8)}
        if (r, i) == (5, 0):
            return {"f": words(12, hit=5, gold=1)}
        return {"f": words(12, hit=int(i == 1))}

    d = built(ranged(8, make))
    assert [h.key for h in ask(d, Bool(must=(HIT,), filter=(GOLD,)), 1)] == ["0.5.0"]


def must_not_blocks() -> None:
    # §8: must_not "is not considered" for can match; its blocks count only where the query can match.
    def make(r: int, i: int) -> Fields:
        hit = int(r < 4 and i < 4)
        if (r, i) == (1, 7):
            return {"f": words(hit=5)}
        return {"f": words(hit=hit, gold=int(r >= 4 or (r, i) in ((1, 0), (2, 1))))}

    d = built(ranged(8, make))
    cold(d)
    query = Bool(must=(HIT,), must_not=(GOLD,))
    assert [h.key for h in ask(d, query, 1)] == ["0.1.7"]
    scan(d, query)


def term_once() -> None:
    # §8: "all terms that occur anywhere in the query ... each counted once"
    d = built(ranged(5, lambda r, i: {"f": words(hit=2 if i == 0 else 0)}))
    cold(d)
    query = Bool(should=(HIT, HIT, Phrase("f", "hit hit"), Bool(filter=(HIT,))), must=(HIT,))
    scan(d, query, tight=False)
    cold(d)
    ask(d, query, 3, tight=False)


def phrase_needs_every_term() -> None:
    # §8: "Phrase: there is at least one phrase term, and each of them has a block there"
    def make(r: int, i: int) -> Fields:
        if i:
            return {"f": words()}
        return {"f": [words(x=1), words(y=1), words(x=1, y=1), words(y=1, x=1), words(x=2)][r]}

    d = built(ranged(5, make))
    for query in (Phrase("f", "x y"), Bool(should=(Phrase("f", "x y"),)), Phrase("f", "x nothing")):
        cold(d)
        scan(d, query)
        cold(d)
        ask(d, query, 3, tight=False)


def phrase_ceiling() -> None:
    # §8: a phrase that cannot match in a range adds nothing to the ceiling there.
    def make(r: int, i: int) -> Fields:
        if (r, i) == (1, 0):
            return {"f": words(x=1, y=1, gold=1)}
        if i == 0:
            return {"f": words(x=1, gold=int(r == 3))}
        return {"f": words()}

    d = built(ranged(6, make))
    assert [h.key for h in ask(d, Bool(should=(Phrase("f", "x y"), GOLD)), 1)] == ["0.1.0"]


def clustered(r: int, i: int) -> Fields:
    return {"f": words(hit=1 + i % 3, bad=int(r == 0)), "k": "a", "n": 100 * r + i}


def sorted_first_ranges(direction: str) -> None:
    # §8: "of search with sort: ... the ranges where it can match and that contain a candidate"
    d = built(ranged(6, clustered))
    cold(d)
    of = picture_of(d)
    sort: Sort = ("n", "asc" if direction == "asc" else "desc")
    after = None
    for _ in range(4):
        hits = ask(d, HIT, 7, sort, after, of=of)
        after = hits[-1]


def sorted_ties_and_missing() -> None:
    # §5: "documents without a number last in both directions; equal ones in insertion order"
    def make(r: int, i: int) -> Fields:
        fields: dict[str, str | int | list[str]] = {"f": words(hit=1)}
        if i % 4 != 3:
            fields["n"] = r // 2
        return fields

    d = built(ranged(6, make))
    for direction in ("asc", "desc"):
        cold(d)
        of = picture_of(d)
        sort: Sort = ("n", "asc" if direction == "asc" else "desc")
        first = ask(d, HIT, 5, sort, of=of)
        ask(d, HIT, 5, sort, first[-1], of=of)
        full = of[1].ranking(HIT, sort)
        ask(d, HIT, 10, sort, full[60], of=of)
        ask(d, HIT, 100, sort, of=of, tight=False)


def candidates_need_not_match() -> None:
    # §8: a candidate is judged "by its number and insertion order alone"
    d = built(ranged(6, clustered))
    query = Bool(must=(HIT,), must_not=(Term("f", "bad"),))
    hits = ask(d, query, 3, ("n", "asc"))
    assert [h.value for h in hits] == [100, 101, 102]


def sorted_after_set_number() -> None:
    d = built(ranged(6, clustered))
    d.commit()
    d.set_number("0.5.3", "n", -1)
    d.set_number("0.0.0", "n", 9000)
    d.set_number("0.1.1", "n", None)
    cold(d)
    assert [h.key for h in ask(d, HIT, 1, ("n", "asc"))] == ["0.5.3"]
    cold(d)
    assert [h.key for h in ask(d, HIT, 2, ("n", "desc"))] == ["0.0.0", "0.5.15"]


def sorted_with_range() -> None:
    # §8: Range can match where "the number of some live document there is within the limits"
    d = built(ranged(6, clustered))
    query = Bool(must=(HIT,), filter=(Range("n", 300, None),))
    assert [h.value for h in ask(d, query, 3, ("n", "asc"))] == [300, 301, 302]
    scan(d, Bool(must=(HIT,), filter=(Range("n", 200, 250),)))


def split_words(r: int, i: int) -> Fields:
    return {"f": words(hit=int(r < 5 and i < 4), gold=int(r >= 3 and 2 <= i < 6)), "k": "a", "n": 100 * r + i}


def scans_where_both_can_match() -> None:
    # §8: "count, facet and delete_where: at most the number of blocks of the query in the ranges where it
    # can match"
    d = built(ranged(8, split_words))
    query = Bool(must=(HIT, GOLD))
    cold(d)
    scan(d, query)
    cold(d)
    d.delete_where(query)
    assert d.used < block_total(BLOCKS, d.layout.choices[0], query)
    scan(d, HIT, tight=False)


def numbers_and_dead_ranges() -> None:
    # §8: "A query can match in a range if the range has a live document and ..."
    d = built(ranged(8, split_words))
    for r in (1, 2):
        for i in range(16):
            d.delete(f"0.{r}.{i}")
    cold(d)
    scan(d, HIT)
    ask(d, HIT, 100, tight=True)
    cold(d)
    scan(d, Bool(must=(HIT,), filter=(Range("n", 400, 499),)))
    scan(d, Bool(should=(Bool(must=(GOLD,), filter=(Range("n", 0, 99),)),)))
    cold(d)
    d.delete_where(Bool(must=(HIT,), filter=(Range("n", None, 99),)))
    scan(d, HIT)


def merges_read_blocks_once() -> None:
    # §8: "of run: by at most the number of all blocks in the merged segments; of maybe_merge: by at most
    # that number for every merge it makes"
    def make(r: int, i: int) -> Fields:
        return {"f": words(hit=1, gold=int(i == r), bee=i % 2), "k": "a"}

    d = built(ranged(3, make), ranged(2, make), config=Config(max_segments=2))
    d.delete("0.1.0")
    o = d.begin(d.live_segments())
    assert o
    d.run(o)
    d.finish(o)
    for i, fields in enumerate(ranged(2, make)):
        d.put(f"x{i}", fields)
    d.flush()
    for i, fields in enumerate(ranged(1, make)):
        d.put(f"y{i}", fields)
    d.flush()
    d.delete("x3")
    d.maybe_merge()
    assert len(d.live_segments()) <= 2
    ask(d, GOLD, 100, tight=False)


CASES_14: dict[str, Case] = {
    "quiet_calls": quiet_calls,
    "after_deletes": partial(after_deletes, False),
    "reopened_after_deletes": partial(after_deletes, True),
    "merged_with_deletes": merged_with_deletes,
    "after_rollback": after_rollback,
    "deletes_after_prepare": deletes_after_prepare,
    "old_searcher": old_searcher,
    "frequency_and_length_apart": frequency_and_length_apart,
    "average_moves_the_best": average_moves_the_best,
    "deleted_in_ceiling": deleted_in_ceiling,
    "best_segment_last_1": partial(best_segment_last, 1),
    "best_segment_last_2": partial(best_segment_last, 2),
    "limit_ten": limit_ten,
    "pages": pages,
    "ties_at_the_end": ties_at_the_end,
    "fewer_than_limit": fewer_than_limit,
    "should_in_part": should_in_part,
    "must_and_should": must_and_should,
    "nested_bool": nested_bool,
    "filter_adds_nothing": filter_adds_nothing,
    "must_not_blocks": must_not_blocks,
    "term_once": term_once,
    "phrase_needs_every_term": phrase_needs_every_term,
    "phrase_ceiling": phrase_ceiling,
    "sort_ascending": partial(sorted_first_ranges, "asc"),
    "sort_descending": partial(sorted_first_ranges, "desc"),
    "sort_ties_and_missing": sorted_ties_and_missing,
    "sort_candidates": candidates_need_not_match,
    "sort_after_set_number": sorted_after_set_number,
    "sort_with_range": sorted_with_range,
    "scans": scans_where_both_can_match,
    "scans_numbers_and_dead": numbers_and_dead_ranges,
    "merges": merges_read_blocks_once,
}


@table(CASES_14)
def test_14_decoded_blocks(case: Case) -> None:
    case()


# ---------------------------------------------------------------------------------------------------------
# 15: random programs
#
# A program is a list of (operation, arguments, fail_after). Arguments that point at something that exists
# only at run time are numbers taken modulo what there is, so that any subsequence is a program too.

Op = tuple[str, tuple[object, ...], int | None]
TOKENS = ("a", "b", "c", "d", "A", "B")


def random_schema(rng: random.Random) -> Schema:
    gaps = (0, 1, 3, 100)
    synonyms: Mapping[str, tuple[str, ...]] = rng.choice(
        [{}, {"a": ("b",)}, {"b": ("c", "B x")}, {"c": ("c", "a", "a")}]
    )
    return {
        "s": Text(gap=rng.choice(gaps), copy_to=rng.choice([(), ("t",), ("j",), ("t", "j")])),
        "t": Text(
            stopwords=frozenset(rng.sample("abc", rng.randint(0, 1))),
            synonyms=synonyms,
            gap=rng.choice(gaps),
            copy_to=rng.choice([(), ("s",)]),
        ),
        "k": Keyword(copy_to=rng.choice([(), ("t",), ("j",)])),
        "j": Keyword(),
        "n": Number(),
        "m": Number(),
    }


def random_value(rng: random.Random) -> str:
    words = [rng.choice(TOKENS) for _ in range(rng.choice((0, 1, 1, 2, 2, 3, 4)))]
    return rng.choice((" ", " ", "-", ", ", "_")).join(words)


def random_fields(rng: random.Random) -> dict[str, str | int | list[str]]:
    fields: dict[str, str | int | list[str]] = {}
    for name in ("s", "t", "k", "j"):
        if rng.random() < 0.55:
            values = [random_value(rng) for _ in range(rng.choice((0, 1, 1, 2, 3)))]
            fields[name] = values[0] if len(values) == 1 else values
    for name in ("n", "m"):
        if rng.random() < 0.6:
            fields[name] = rng.randint(-2, 4)
    return fields


def random_query(rng: random.Random, depth: int = 0) -> Query:
    kind = rng.choice(("term", "term", "phrase", "phrase", "range", "bool" if depth < 2 else "term"))
    name = rng.choice(("s", "t", "t", "k", "j"))
    if kind == "term":
        return Term(name, random_value(rng) if name in "kj" else rng.choice(("a", "b", "c", "d", "B x")))
    if kind == "phrase":
        words = " ".join(rng.choice("abcd") for _ in range(rng.choice((1, 2, 2, 3))))
        return Phrase(name, words, rng.choice((0, 0, 1, 2, 3, 4, 101, 104)))
    if kind == "range":
        low, high = rng.choice((None, -1, 0, 2)), rng.choice((None, 0, 2, 4))
        return Range(rng.choice("nm"), low, high)
    must, should, must_not, filters = (
        tuple(random_query(rng, depth + 1) for _ in range(rng.choice(sizes)))
        for sizes in ((0, 0, 1), (0, 1, 2), (0, 0, 0, 1), (0, 0, 0, 1))
    )
    return Bool(must, should, must_not, filters)


def random_op(rng: random.Random, weights: Mapping[str, int] | None = None) -> Op:
    weights = weights or WEIGHTS
    name = rng.choices(list(weights), weights=list(weights.values()))[0]
    key = f"k{rng.randrange(9)}"
    pick = rng.randrange(1000)
    args: tuple[object, ...] = (pick,)
    if name == "put":
        args = (key, random_fields(rng))
    elif name == "bad_put":
        args = (key, rng.choice(BAD_FIELDS[:4]))
    elif name == "set_number":
        args = (key, rng.choice("nmnmn"), rng.choice((None, -3, 0, 1, 5)))
    elif name == "delete":
        args = (key,)
    elif name == "delete_where":
        args = (random_query(rng, 1) if rng.random() < 0.9 else rng.choice(BAD_QUERIES),)
    elif name == "check":
        args = tuple(random_query(rng) for _ in range(6))
    elif name in ("publish", "commit"):
        args = (rng.random() < 0.25,)
    elif name == "reopen":
        args = (rng.random() < 0.6, pick)
    fail = rng.choice((0, 0, 1, 2, 3, 5)) if rng.random() < 0.14 else None
    return name, args, fail


WEIGHTS = {
    "put": 30,
    "bad_put": 1,
    "set_number": 8,
    "delete": 6,
    "delete_where": 3,
    "flush": 8,
    "searcher": 3,
    "old": 3,
    "begin": 8,
    "run": 8,
    "finish": 8,
    "abort": 2,
    "maybe_merge": 3,
    "prepare": 5,
    "publish": 5,
    "cancel": 2,
    "commit": 6,
    "rollback": 2,
    "hold": 3,
    "release": 2,
    "reopen": 2,
    "check": 6,
}


def bulk_documents(size: int, seed: int) -> list[tuple[str, dict[str, str | int | list[str]]]]:
    """Many short documents, so that segments span many ranges: words and numbers come in clusters."""
    rng = random.Random(seed)
    documents = []
    for i in range(size):
        part = i // 16
        words = [rng.choice("ab") for _ in range(rng.randint(1, 4))]
        words += ["c"] * ((part + seed) % 3 == 0) * rng.randint(0, 2)
        words += ["d"] * (rng.random() < 0.04)
        fields: dict[str, str | int | list[str]] = {"t": " ".join(words), "n": part + rng.randint(0, 1)}
        if rng.random() < 0.3:
            fields["k"] = rng.choice("abcd")
        if (part + seed) % 4 == 1:
            fields["s"] = rng.choice(("a b", "c d", "b a c"))
        documents.append((f"b{i}", fields))
    return documents


class Watch:
    """§7 Small commits, wherever a random program happens to make a series."""

    def __init__(self) -> None:
        self.restart()

    def restart(self) -> None:
        """A new Index: its first commit begins a series."""
        self.commits = self.changes = self.written = 0
        self.since = self.captured = self.prepared = 0  # changes and bytes not yet in a published commit
        self.ended = True  # the next commit begins a series
        self.new = False  # something that the next commit has to store as a new segment
        self.was_ended = self.was_new = False
        self.bounded = False
        self.most = self.lately = (0, 0)  # the greatest S and n: of the series, and since the last commit

    def note(self, d: Duo, name: str, done: object, written: int, docs: int) -> None:
        """After one operation: ``done`` is what Duo returned, ``docs`` the documents before it."""
        infos = d.ix.segments()
        self.lately = (max(self.lately[0], len(infos)), max(self.lately[1], sum(i.docs for i in infos)))
        if name in ("delete", "set_number") and done:
            self.since += 1
        elif name == "delete_where" and done:
            self.since += docs - len(d.m.docs)
        elif name in ("prepare", "commit") and done:
            self.captured, self.since, self.prepared = self.since, 0, written if name == "prepare" else 0
            self.was_ended, self.ended = self.ended, False
            self.was_new, self.new = self.new, False
            if name == "commit":
                self._published(d, written)
        elif name == "publish" and done:
            self._published(d, written)
        elif name == "cancel" and done:
            self.since += self.captured
            self.ended = self.ended or self.was_ended
            self.new = self.new or self.was_new
        elif name == "rollback" and done:
            self.ended, self.new = True, False
        # "after a successful call that is not one of ...". A maybe_merge that fails may still have merged.
        elif name == "maybe_merge" or (
            name in ("put", "bulk", "flush", "begin", "run", "finish", "abort") and (done or name == "bulk")
        ):
            self.ended = True
            self.new |= name in ("put", "bulk", "finish", "maybe_merge")

    def _published(self, d: Duo, written: int) -> None:
        infos = d.ix.segments()
        s, n = len(infos), sum(i.docs for i in infos)
        if self.ended:
            self.bounded = False  # a call came between prepare_commit and publish: nothing is claimed
        else:
            if self.was_ended:
                self.commits = self.changes = self.written = 0
                self.most = (0, 0)
                # "If the first commit of the series stores no new segment"
                self.bounded = not self.was_new
            self.commits += 1
            self.changes += self.captured
            self.written += self.prepared + written
            self.most = max(self.most[0], self.lately[0]), max(self.most[1], self.lately[1])
            if self.bounded:
                allowed = series_bytes(self.commits, self.most[0], self.changes, self.most[1])
                assert self.written <= allowed, (
                    f"a series of {self.commits} commits wrote {self.written} bytes, at most "
                    f"{allowed:.0f} (D={self.changes}, S and n at most {self.most})"
                )
        self.lately = (s, n)
        # "After every publish of an index ... the last commit needs at most 3 + S*(2 + log2(1 + n)) files";
        # all files are needed by it when nothing else holds any (§7 Files).
        if not d.merging() and not d.dirty and not d.m.held - {d.m.last}:
            files, most = len(d.d.names()), 3 + s * (2 + math.log2(1 + n))
            assert files <= most, f"{files} files, at most {most:.0f} (S={s}, n={n})"


# What §7 lists for a series, and the commit calls: programs that end with these make long series.
SERIES_WEIGHTS = {
    "set_number": 10,
    "delete": 8,
    "delete_where": 1,
    "searcher": 1,
    "old": 1,
    "prepare": 2,
    "publish": 3,
    "cancel": 1,
    "commit": 14,
    "hold": 1,
    "release": 1,
    "check": 1,
}


def step(d: Duo, op: Op, pictures: list[tuple[Answers, Snapshot]], watch: Watch) -> None:
    name, args, fail = op
    d.fail = fail
    pick = args[0] if args and isinstance(args[0], int) else 0
    before, docs, directory = d.d.written, len(d.m.docs), d.d
    done: object = False
    if name == "bulk":
        for key, fields in bulk_documents(int(str(args[0])), int(str(args[1]))):
            d.put(key, fields)
    elif name in ("put", "set_number", "delete", "delete_where"):
        done = getattr(d, name)(*args)
    elif name == "bad_put":
        d.raises(DocumentError, partial(d.ix.put, *args))  # type: ignore[arg-type]
    elif name in ("flush", "maybe_merge", "prepare", "cancel", "rollback", "hold"):
        done = getattr(d, name)()
    elif name == "searcher":
        opened = d.searcher()
        if opened:
            pictures.append(opened)
            del pictures[:-3]
    elif name == "old" and pictures:
        searcher, snap = pictures[pick % len(pictures)]
        queries: list[Query] = [Term("t", "a"), Term("j", "a"), Phrase("s", "a b", 2)]
        if d.light:
            compare_lightly(searcher, snap, queries)
        else:
            compare(searcher, snap, queries, full=False)
    elif name == "begin":
        live = d.live_segments()
        names = [n for i, n in enumerate(live) if pick >> i & 1]
        if live and not names:
            names = live[pick % len(live) :][:2]
        if pick % 17 == 0:
            names = [*names, *sorted(d.merging())[:1], "no such segment"][: 1 + pick % 3]
        done = d.begin(names)
    elif name in ("run", "finish", "abort") and d.merges:
        # mostly an open merge, sometimes a closed one
        ready = [o for o in d.merges if o.open and (name == "abort" or o.ran == (name == "finish"))]
        usable = ready if pick % 7 else d.merges
        if usable:
            done = getattr(d, name)(usable[pick % len(usable)])
    elif name in ("publish", "commit"):
        done = d.publish() if name == "publish" else d.commit()
        written = d.d.written - before
        watch.note(d, name, done, written, docs)
        if done and args[0] and not d.merging() and not d.dirty:
            d.check_files()
    elif name == "release":
        choices = [*sorted(d.m.held), d.m.last, 10**9]
        d.release(choices[pick % len(choices)])
    elif name == "reopen":
        others = [None, d.m.last, *sorted(d.m.held)]
        d.reopen(others[int(str(args[1])) % len(others)], crash=bool(args[0]))
    elif name == "check":
        d.check([q for q in args if isinstance(q, Term | Phrase | Range | Bool)], full=False)
    if d.d is not directory:
        watch.restart()
    elif name not in ("publish", "commit"):
        watch.note(d, name, done, d.d.written - before, docs)
    d.fail = None
    d.check_segments()
    if fail is not None:
        d.check_crash()


def run_program(schema: Schema, config: Config, ops: Sequence[Op]) -> None:
    """Replay a program that a failure printed."""
    d = Duo(schema, config, thorough=True, track=True)
    d.light = any(name == "bulk" for name, _, _ in ops)
    pictures: list[tuple[Answers, Snapshot]] = []
    watch = Watch()
    for op in ops:
        step(d, op, pictures, watch)
    d.check()
    for searcher, snap in pictures:
        if d.light:
            compare_lightly(searcher, snap, [Bool(), Term("t", "a")])
        else:
            compare(searcher, snap, full=False, queries=[Bool(), Term("t", "a")])


def failure_of(schema: Schema, config: Config, ops: Sequence[Op]) -> str | None:
    try:
        run_program(schema, config, ops)
    except (Exception, pytest.fail.Exception):
        return traceback.format_exc(limit=-6)
    return None


def shrink(schema: Schema, config: Config, ops: list[Op], seconds: float) -> list[Op]:
    deadline = time.monotonic() + seconds
    size = max(1, len(ops) // 2)
    while time.monotonic() < deadline:
        at, removed = 0, False
        while at < len(ops) and time.monotonic() < deadline:
            trial = ops[:at] + ops[at + size :]
            if failure_of(schema, config, trial):
                ops, removed = trial, True
            else:
                at += size
        if size == 1 and not removed:
            break
        size = max(1, size // 2)
    return ops


def test_15_random_programs() -> None:
    """Everything above at once; HIDDEN_SEED chooses the programs."""
    seed = int(os.environ.get("HIDDEN_SEED", "1"))
    for number in range(PROGRAMS):
        rng = random.Random(f"{seed}/{number}")
        schema = random_schema(rng)
        config = Config(buffer_docs=rng.choice((1, 2, 3, 5, 1000)), max_segments=rng.choice((1, 2, 3, 8)))
        ops = [random_op(rng) for _ in range(rng.choice((25, 60, 90)))]
        if number % BULK_EVERY == 0:
            # A few programs start from segments of many ranges.
            config = Config(buffer_docs=1000, max_segments=rng.choice((1, 2, 3)))
            first: Op = ("bulk", (rng.randint(40, 200), rng.randrange(1000)), None)
            second: Op = ("bulk", (rng.randint(20, 60), rng.randrange(1000)), None)
            ops = [first, ("flush", (), None), *ops[:12], second, ("flush", (), None), *ops[12:24]]
        elif number % SERIES_EVERY == 1:
            # The second half only deletes, renumbers and commits; a rollback after a commit gives the
            # series a first commit that stores nothing new.
            half = len(ops) // 2
            ops[half:] = [random_op(rng, SERIES_WEIGHTS) for _ in range(len(ops) - half)]
            ops[half:half] = [("cancel", (), None), ("commit", (False,), None), ("rollback", (), None)]
        error = failure_of(schema, config, ops)
        if error:
            ops = shrink(schema, config, ops, 10)
            error = failure_of(schema, config, ops) or error
            pytest.fail(
                f"HIDDEN_SEED={seed}, program {number}. Replay with:\n"
                f"run_program({schema!r}, {config!r}, {ops!r})\n{error}",
                pytrace=False,
            )
