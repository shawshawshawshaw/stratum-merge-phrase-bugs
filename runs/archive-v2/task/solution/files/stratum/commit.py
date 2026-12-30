"""Commits on a directory: file names, manifests, two-phase publication and cleaning up."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .analysis import Analyse
from .api import CommitError, StorageError
from .codec import Writer, frame, unframe
from .directory import Directory
from .merge import Part
from .overlay import Overlay
from .segment import Segment

MAGIC = b"SC"
SEGMENT, OVERLAY, PENDING, COMMIT = "seg", "del", "tmp", "commit"

_NUMBERED = re.compile(rf"({SEGMENT}|{OVERLAY}|{PENDING}|{COMMIT})-(\d+)")


@dataclass(frozen=True)
class Commit:
    """``files``: everything the commit needs apart from its manifest."""

    generation: int
    next_seq: int
    parts: tuple[Part, ...]
    files: frozenset[str]

    @property
    def manifest(self) -> str:
        return f"{COMMIT}-{self.generation}"


def generations(directory: Directory) -> list[int]:
    matches = (_NUMBERED.fullmatch(name) for name in directory.names())
    return [int(m[2]) for m in matches if m and m[1] == COMMIT]


class Names:
    """Names for new files that no file of the directory has."""

    def __init__(self, directory: Directory) -> None:
        matches = (_NUMBERED.fullmatch(name) for name in directory.names())
        self._last = max((int(m[2]) for m in matches if m and m[1] != COMMIT), default=0)

    def new(self, kind: str) -> str:
        self._last += 1
        return f"{kind}-{self._last}"


def write_segment(directory: Directory, names: Names, segment: Segment) -> None:
    """Write a new segment and give it the name of its file."""
    name = names.new(SEGMENT)
    directory.write(name, segment.encode())
    segment.name = name


class Transaction:
    """Writes the files of a commit up to the point where one rename makes it valid.

    Nothing of the index is touched; `keep` records the overlay files once the commit is certain to stay.
    """

    def __init__(self, directory: Directory, names: Names) -> None:
        self.directory = directory
        self.names = names
        self.created: list[str] = []
        self.pending = ""
        self._overlay_files: list[tuple[Overlay, str]] = []

    def segment(self, segment: Segment) -> None:
        write_segment(self.directory, self.names, segment)
        self.created.append(segment.name)

    def prepare(self, generation: int, next_seq: int, parts: Sequence[Part]) -> Commit:
        out = Writer()
        out.uint(generation)
        out.uint(next_seq)
        out.uint(len(parts))
        files = []
        for segment, overlay in parts:
            files.append(segment.name)
            out.uint(_number(segment.name))
            if overlay.empty:
                out.uint(0)
                continue
            name = overlay.file
            if name is None:
                name = self.names.new(OVERLAY)
                self.directory.write(name, overlay.encode(segment))
                self.created.append(name)
                self._overlay_files.append((overlay, name))
            files.append(name)
            out.uint(_number(name) + 1)
        self.pending = self.names.new(PENDING)
        self.directory.write(self.pending, frame(MAGIC, out))
        self.created.append(self.pending)
        self.directory.sync([*files, self.pending])
        return Commit(generation, next_seq, tuple((s, o.freeze()) for s, o in parts), frozenset(files))

    def publish(self, commit: Commit) -> None:
        self.directory.rename(self.pending, commit.manifest)

    def keep(self) -> None:
        for overlay, name in self._overlay_files:
            overlay.file = name

    def discard(self) -> None:
        """Remove what this transaction wrote. Deleting never fails."""
        for name in self.created:
            self.directory.delete(name)


def load(directory: Directory, generation: int | None, analyse: Analyse) -> Commit:
    """Read a commit and every file it needs."""
    available = generations(directory)
    if generation is None:
        generation = max(available, default=None)
    if generation is None or generation not in available:
        raise CommitError(f"no commit with generation {generation}")
    source = unframe(MAGIC, directory.read(f"{COMMIT}-{generation}"))
    if source.uint() != generation:
        raise StorageError("manifest has the wrong generation")
    next_seq = source.uint()
    parts = []
    files = []
    for _ in range(source.uint()):
        name = f"{SEGMENT}-{source.uint()}"
        segment = Segment.decode(name, directory.read(name))
        files.append(name)
        number = source.uint()
        if number:
            name = f"{OVERLAY}-{number - 1}"
            overlay = Overlay.decode(name, segment, directory.read(name), analyse)
            files.append(name)
        else:
            overlay = Overlay().freeze()
        parts.append((segment, overlay))
    source.done()
    return Commit(generation, next_seq, tuple(parts), frozenset(files))


def clean(directory: Directory, commits: Iterable[Commit], files: Iterable[str]) -> None:
    """Delete every file that neither ``commits`` nor ``files`` refer to; this is the only such rule.

    Manifests go first, so that no commit is ever visible with files missing.
    """
    needed = set(files)
    for commit in commits:
        needed.add(commit.manifest)
        needed.update(commit.files)
    unneeded = [name for name in directory.names() if name not in needed]
    unneeded.sort(key=lambda name: not name.startswith(COMMIT))
    for name in unneeded:
        directory.delete(name)


def _number(name: str) -> int:
    return int(name.rpartition("-")[2])
