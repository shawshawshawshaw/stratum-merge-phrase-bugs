"""The index: the buffer, the segments, open merges and commits, and the rules between them."""

from __future__ import annotations

from collections.abc import Sequence

from . import commit as commits
from .analysis import Analyzer
from .api import (
    CommitError,
    Config,
    DocumentError,
    Fields,
    MergeError,
    Query,
    Schema,
    SegmentInfo,
    StorageError,
)
from .buffer import Buffer
from .directory import Directory
from .merge import Merge, Part
from .overlay import Overlay
from .searcher import Searcher
from .segment import Document, Segment, SegmentBuilder

_Prepared = tuple[commits.Transaction, commits.Commit, bool]  # the last: it flushed the buffer


class Index:
    """Use `create` or `open`. An index is used from one thread.

    Every method does what can fail (writing files) before it changes anything here.
    """

    def __init__(
        self, directory: Directory, analyzer: Analyzer, config: Config, last: commits.Commit
    ) -> None:
        self._directory = directory
        self._analyzer = analyzer
        self._config = config
        self._names = commits.Names(directory)
        self._buffer = Buffer(SegmentBuilder(analyzer.indexed, analyzer.keywords, analyzer.numbers))
        self._parts: list[Part] = list(last.parts)
        self._next_seq = last.next_seq
        self._merges: list[Merge] = []
        self._last = last
        self._pending: tuple[commits.Transaction, commits.Commit] | None = None
        self._held: dict[int, commits.Commit] = {}

    @classmethod
    def create(cls, directory: Directory, schema: Schema, config: Config = Config()) -> Index:  # noqa: B008
        analyzer = Analyzer(schema)
        transaction = commits.Transaction(directory, commits.Names(directory), {})
        try:
            first = transaction.prepare(1, 0, [])
            transaction.publish(first)
        except StorageError:
            transaction.discard()
            raise
        return cls(directory, analyzer, config, first)

    @classmethod
    def open(
        cls,
        directory: Directory,
        schema: Schema,
        config: Config = Config(),  # noqa: B008
        generation: int | None = None,
    ) -> Index:
        analyzer = Analyzer(schema)
        return cls(directory, analyzer, config, commits.load(directory, generation, analyzer.summarise))

    # Documents

    def put(self, key: str, fields: Fields) -> None:
        values, numbers = self._analyzer.check(key, fields)
        document = Document(key, self._next_seq, values, numbers, self._analyzer.analyse(values))
        old = self._find(key)
        if len(self._buffer) + (key not in self._buffer) >= self._config.buffer_docs:
            segment = self._buffer.build_with(document)
            self._write_segment(segment)
            self._buffer.clear()
            self._parts.append((segment, Overlay()))
        else:
            self._buffer.add(document)
        if old is not None:
            self._delete_stored(*old)
        self._next_seq += 1

    def set_number(self, key: str, name: str, value: int | None) -> bool:
        if value is not None:
            value = self._analyzer.check_number(name, value)
        elif name not in self._analyzer.numbers:
            raise DocumentError(f"not a number field: {name!r}")
        if key in self._buffer:
            self._buffer.set_number(key, name, value)
            return True
        found = self._find(key)
        if found is None:
            return False
        number, doc = found
        segment, overlay = self._parts[number]
        changed = overlay.set_number(segment, name, doc, value)
        if changed is not overlay:
            self._replace_overlay(number, changed, doc)
        return True

    def delete(self, key: str) -> bool:
        if self._buffer.remove(key):
            return True
        found = self._find(key)
        if found is None:
            return False
        self._delete_stored(*found)
        return True

    def delete_where(self, query: Query) -> int:
        keys = list(Searcher(self._analyzer, self._picture()).matching_keys(query))
        for key in keys:
            self.delete(key)
        return len(keys)

    def _find(self, key: str) -> tuple[int, int] | None:
        """Where a key lives in the segments: number of the segment and of the document."""
        for number, (segment, overlay) in enumerate(self._parts):
            doc = segment.doc_of.get(key)
            if doc is not None and overlay.is_live(doc):
                return number, doc
        return None

    def _delete_stored(self, number: int, doc: int) -> None:
        segment, overlay = self._parts[number]
        self._replace_overlay(number, overlay.delete(segment, doc), doc)

    def _replace_overlay(self, number: int, overlay: Overlay, doc: int) -> None:
        segment = self._parts[number][0]
        self._parts[number] = (segment, overlay)
        for merge in self._merges:
            merge.note(segment.name, doc)

    # Segments and searching

    def flush(self) -> None:
        if not len(self._buffer):
            return
        segment = self._buffer.view()
        self._write_segment(segment)
        self._buffer.clear()
        self._parts.append((segment, Overlay()))

    def searcher(self) -> Searcher:
        return Searcher(self._analyzer, self._picture())

    def segments(self) -> tuple[SegmentInfo, ...]:
        return tuple(SegmentInfo(s.name, len(s), o.live(s)) for s, o in self._parts)

    def _picture(self) -> list[Part]:
        """The segments and, without writing it, the buffer."""
        parts = list(self._parts)
        if len(self._buffer):
            parts.append((self._buffer.view(), Overlay()))
        return parts

    def _write_segment(self, segment: Segment) -> None:
        segment.note_terms(self._analyzer.summarise)
        commits.write_segment(self._directory, self._names, segment)

    def _busy(self) -> set[str]:
        return {name for merge in self._merges for name in merge.names}

    def _prune(self) -> None:
        """Forget segments without live documents that no merge needs."""
        busy = self._busy()
        self._parts = [(s, o) for s, o in self._parts if o.live(s) or s.name in busy]

    # Merges

    def begin_merge(self, names: Sequence[str]) -> Merge:
        wanted = list(names)
        if not wanted:
            raise MergeError("nothing to merge")
        if len(set(wanted)) != len(wanted):
            raise MergeError("a segment is named twice")
        parts = {segment.name: (segment, overlay) for segment, overlay in self._parts}
        busy = self._busy()
        for name in wanted:
            if name not in parts:
                raise MergeError(f"no such segment: {name!r}")
            if name in busy:
                raise MergeError(f"segment is being merged: {name!r}")
        merge = Merge([parts[name] for name in wanted], self._write_segment)
        self._merges.append(merge)
        return merge

    def finish_merge(self, merge: Merge) -> None:
        if merge not in self._merges:
            raise MergeError("the merge is not open")
        if not merge.done:
            raise MergeError("the merge has not run")
        current = {segment.name: overlay for segment, overlay in self._parts}
        overlay = merge.reconcile([current[name] for name in merge.names])
        first = next(i for i, (s, _) in enumerate(self._parts) if s.name in merge.names)
        self._parts = [(s, o) for s, o in self._parts if s.name not in merge.names]
        output = merge.output
        if output is not None:
            if overlay.live(output):
                self._parts.insert(first, (output, overlay))
            else:
                self._directory.delete(output.name)
        self._end(merge)

    def abort_merge(self, merge: Merge) -> None:
        if merge not in self._merges:
            raise MergeError("the merge is not open")
        if merge.output is not None:
            self._directory.delete(merge.output.name)
        self._end(merge)

    def maybe_merge(self) -> None:
        busy = self._busy()
        free = [(s, o) for s, o in self._parts if o.live(s) and s.name not in busy]
        limit = max(self._config.max_segments, 1)
        if len(free) > limit:
            free.sort(key=lambda part: part[1].live(part[0]))
            merge = self.begin_merge([s.name for s, _ in free[: len(free) - limit + 1]])
            try:
                merge.run()
            except StorageError:
                merge.open = False  # not `abort_merge`: a failed call must not even drop empty segments
                self._merges.remove(merge)
                raise
            self.finish_merge(merge)
        self._prune()

    def _end(self, merge: Merge) -> None:
        merge.open = False
        self._merges.remove(merge)
        self._prune()

    # Commits

    def prepare_commit(self) -> None:
        transaction, commit, flushed = self._prepare()
        self._install(transaction, commit, flushed)
        self._pending = (transaction, commit)

    def publish(self) -> int:
        if self._pending is None:
            raise CommitError("no commit is pending")
        transaction, commit = self._pending
        if commit.fits(self._parts):
            transaction.publish(commit)
        else:
            commit = self._publish_packed(commit)
        now = {s.name: o for s, o in self._parts}
        commit = commits.Commit(commit.generation, commit.next_seq, tuple((s, now.get(s.name, o)) for s, o in commit.parts), commit.files, commit.packs)
        self._pending = None
        self._adopt(commit)
        return commit.generation

    def _publish_packed(self, commit: commits.Commit) -> commits.Commit:
        """For a commit with too many files, because merges since it was prepared left few segments."""
        transaction = commits.Transaction(self._directory, self._names, commit.packs)
        try:
            packed = transaction.pack(commit)
            transaction.publish(packed)
        except StorageError:
            transaction.discard()
            raise
        return packed

    def cancel_commit(self) -> None:
        if self._pending is None:
            raise CommitError("no commit is pending")
        self._directory.delete(self._pending[0].pending)
        self._pending = None

    def commit(self) -> int:
        transaction, commit, flushed = self._prepare()
        try:
            transaction.publish(commit)
        except StorageError:
            transaction.discard()
            raise
        self._install(transaction, commit, flushed)
        self._adopt(commit)
        return commit.generation

    def rollback(self) -> None:
        for merge in self._merges:
            merge.open = False
            if merge.output is not None:
                self._directory.delete(merge.output.name)
        self._merges = []
        if self._pending is not None:
            self.cancel_commit()
        self._buffer.clear()
        self._parts = list(self._last.parts)

    def hold(self) -> int:
        self._held[self._last.generation] = self._last
        return self._last.generation

    def release(self, generation: int) -> None:
        if generation not in self._held:
            raise CommitError(f"generation {generation} is not held")
        del self._held[generation]

    def _prepare(self) -> _Prepared:
        """Write everything for a commit; nothing here changes, and a failure leaves no file behind."""
        if self._pending is not None:
            raise CommitError("a commit is already pending")
        transaction = commits.Transaction(self._directory, self._names, self._last.packs)
        parts = [(s, o) for s, o in self._parts if o.live(s)]
        flushed = bool(len(self._buffer))
        generation = max([*commits.generations(self._directory), self._last.generation]) + 1
        try:
            if flushed:
                segment = self._buffer.view()
                segment.note_terms(self._analyzer.summarise)
                transaction.segment(segment)
                parts.append((segment, Overlay()))
            commit = transaction.prepare(generation, self._next_seq, parts)
        except StorageError:
            transaction.discard()
            raise
        return transaction, commit, flushed

    def _install(self, transaction: commits.Transaction, commit: commits.Commit, flushed: bool) -> None:
        transaction.keep()
        if flushed:
            self._buffer.clear()
            self._parts.append(commit.parts[-1])
        self._prune()

    def _adopt(self, commit: commits.Commit) -> None:
        """Make ``commit`` the last one and remove what nothing needs any more. Segments whose documents
        were all deleted since it was prepared stay for now: the commit needs their files."""
        self._last = commit
        files = [s.name for s, _ in self._parts]
        files += [delta.name for _, o in self._parts for delta in o.saved]
        files += [m.output.name for m in self._merges if m.output is not None]
        needed = [commit.packs.get(name, name) for name in files]
        commits.clean(self._directory, [commit, *self._held.values()], needed)
