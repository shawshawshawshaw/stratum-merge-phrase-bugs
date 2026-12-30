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


class Index:
    """Use `create` or `open`. An index is used from one thread."""

    def __init__(
        self, directory: Directory, analyzer: Analyzer, config: Config, last: commits.Commit
    ) -> None:
        self._directory = directory
        self._analyzer = analyzer
        self._config = config
        self._names = commits.Names(directory)
        self._buffer = Buffer(SegmentBuilder(analyzer.indexed, analyzer.keywords, analyzer.numbers))
        self._parts: list[Part] = list(last.parts)
        self._unsynced: list[str] = []
        self._merges: list[Merge] = []
        self._last = last
        self._pending: tuple[commits.Transaction, commits.Commit] | None = None
        self._held: dict[int, commits.Commit] = {}

    @classmethod
    def create(cls, directory: Directory, schema: Schema, config: Config = Config()) -> Index:  # noqa: B008
        analyzer = Analyzer(schema)
        transaction = commits.Transaction(directory, commits.Names(directory))
        try:
            first = transaction.prepare(1, [], [])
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
        return cls(directory, Analyzer(schema), config, commits.load(directory, generation))

    # Documents

    def put(self, key: str, fields: Fields) -> None:
        values, numbers = self._analyzer.check(key, fields)
        document = Document(key, values, numbers, self._analyzer.analyse(values))
        self.delete(key)
        self._buffer.add(document)
        if len(self._buffer) >= self._config.buffer_docs:
            self.flush()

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
        segment, overlay, doc = found
        overlay.set_number(segment, name, doc, value)
        return True

    def delete(self, key: str) -> bool:
        if self._buffer.remove(key):
            return True
        found = self._find(key)
        if found is None:
            return False
        _, overlay, doc = found
        overlay.delete(doc)
        return True

    def delete_where(self, query: Query) -> int:
        keys = list(Searcher(self._analyzer, self._picture()).matching_keys(query))
        for key in keys:
            self.delete(key)
        return len(keys)

    def _find(self, key: str) -> tuple[Segment, Overlay, int] | None:
        """Where a key lives in the segments."""
        for segment, overlay in self._parts:
            doc = segment.doc_of.get(key)
            if doc is not None and overlay.is_live(doc):
                return segment, overlay, doc
        return None

    # Segments and searching

    def flush(self) -> None:
        if not len(self._buffer):
            return
        segment = self._buffer.view()
        commits.write_segment(self._directory, self._names, segment)
        self._unsynced.append(segment.name)
        self._buffer.clear()
        self._parts.append((segment, Overlay()))

    def searcher(self) -> Searcher:
        return Searcher(self._analyzer, [(s, o.snapshot()) for s, o in self._picture()])

    def segments(self) -> tuple[SegmentInfo, ...]:
        return tuple(SegmentInfo(s.name, len(s), o.live(s)) for s, o in self._parts)

    def _picture(self) -> list[Part]:
        """The segments and, without writing it, the buffer."""
        parts = list(self._parts)
        if len(self._buffer):
            parts.append((self._buffer.view(), Overlay()))
        return parts

    def _busy(self) -> set[str]:
        return {name for merge in self._merges for name in merge.names}

    def _prune(self) -> None:
        """Forget segments without live documents."""
        self._parts = [(s, o) for s, o in self._parts if o.live(s)]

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
        merge = Merge([parts[name] for name in wanted], self._write_merged)
        self._merges.append(merge)
        return merge

    def _write_merged(self, segment: Segment) -> None:
        commits.write_segment(self._directory, self._names, segment)
        self._unsynced.append(segment.name)

    def _remove_file(self, name: str) -> None:
        if name in self._unsynced:
            self._unsynced.remove(name)
        self._directory.delete(name)

    def finish_merge(self, merge: Merge) -> None:
        if merge not in self._merges:
            raise MergeError("the merge is not open")
        if not merge.done:
            raise MergeError("the merge has not run")
        numbers = [i for i, (s, _) in enumerate(self._parts) if s.name in merge.names]
        parts = [(s, o) for s, o in self._parts if s.name in merge.names]
        live = {s.keys[d] for s, o in parts for d in range(len(s)) if o.is_live(d)}
        self._parts = [(s, o) for s, o in self._parts if s.name not in merge.names]
        if merge.output is not None:
            overlay = Overlay()
            overlay.dead = {merge.output.doc_of[key] for key in merge.output.doc_of if key not in live}
            self._parts.insert(min(numbers, default=0), (merge.output, overlay))
        for name in merge.names:
            if name not in self._last.files:
                self._remove_file(name)
        self._end(merge)

    def abort_merge(self, merge: Merge) -> None:
        if merge not in self._merges:
            raise MergeError("the merge is not open")
        if merge.output is not None:
            self._remove_file(merge.output.name)
        self._end(merge)

    def maybe_merge(self) -> None:
        busy = self._busy()
        free = [(s, o) for s, o in self._parts if o.live(s) and s.name not in busy]
        limit = max(self._config.max_segments, 1)
        if len(free) > limit:
            free.sort(key=lambda part: part[1].live(part[0]))
            merge = self.begin_merge([s.name for s, _ in free[: len(free) - limit + 1]])
            merge.run()
            self.finish_merge(merge)
        self._prune()

    def _end(self, merge: Merge) -> None:
        merge.open = False
        self._merges.remove(merge)
        self._prune()

    # Commits

    def prepare_commit(self) -> None:
        if self._pending is not None:
            raise CommitError("a commit is already pending")
        self.flush()
        self._prune()
        transaction = commits.Transaction(self._directory, self._names)
        unsynced, self._unsynced = self._unsynced, []
        try:
            commit = transaction.prepare(self._last.generation + 1, self._parts, unsynced)
        except StorageError:
            transaction.discard()
            raise
        self._pending = (transaction, commit)

    def publish(self) -> int:
        if self._pending is None:
            raise CommitError("no commit is pending")
        transaction, commit = self._pending
        transaction.publish(commit)
        self._pending = None
        self._adopt(commit)
        return commit.generation

    def cancel_commit(self) -> None:
        if self._pending is None:
            raise CommitError("no commit is pending")
        self._directory.delete(self._pending[0].pending)
        self._pending = None

    def commit(self) -> int:
        self.prepare_commit()
        return self.publish()

    def rollback(self) -> None:
        for merge in self._merges:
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

    def _adopt(self, commit: commits.Commit) -> None:
        """Make ``commit`` the last one and remove what nothing needs any more."""
        self._last = commit
        self._prune()
        files = [s.name for s, _ in self._parts]
        files += [o.file for _, o in self._parts if o.file is not None]
        commits.clean(self._directory, [commit, *self._held.values()], files)
