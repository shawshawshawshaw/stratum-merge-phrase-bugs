"""Commits on a directory: file names, manifests, two-phase publication and cleaning up."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import log2

from .analysis import Summarise
from .api import CommitError, StorageError
from .codec import Writer, frame, unframe
from .directory import Directory
from .merge import Part
from .overlay import Delta, Overlay
from .segment import Segment

MAGIC, PACK_MAGIC = b"SC", b"SP"
SEGMENT, OVERLAY, PACK, PENDING, COMMIT = "seg", "del", "pack", "tmp", "commit"

_NUMBERED = re.compile(rf"({SEGMENT}|{OVERLAY}|{PACK}|{PENDING}|{COMMIT})-(\d+)")


@dataclass(frozen=True)
class Commit:
    """``files``: everything the commit needs apart from its manifest. ``packs``: for files that were packed,
    the file that has their content now."""

    generation: int
    next_seq: int
    parts: tuple[Part, ...]
    files: frozenset[str]
    packs: Mapping[str, str]

    @property
    def manifest(self) -> str:
        return f"{COMMIT}-{self.generation}"

    def fits(self, parts: Sequence[Part]) -> bool:
        """Whether it needs no more files than allowed for an index with the segments ``parts``."""
        stored = sum(len(segment) for segment, _ in parts)
        return 1 + len(self.files) <= 3 + len(parts) * (2 + log2(1 + stored))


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

    Nothing of the index is touched; `keep` records the new overlay files once the commit is certain to stay.
    """

    def __init__(self, directory: Directory, names: Names, packs: Mapping[str, str]) -> None:
        self.directory = directory
        self.names = names
        self.packs = packs
        self.created: list[str] = []
        self.pending = ""
        self._saved: list[tuple[Overlay, tuple[Delta, ...]]] = []

    def segment(self, segment: Segment) -> None:
        write_segment(self.directory, self.names, segment)
        self.created.append(segment.name)

    def prepare(self, generation: int, next_seq: int, parts: Sequence[Part]) -> Commit:
        """Write what no file has yet, then the manifest."""
        out = Writer()
        out.uint(generation)
        out.uint(next_seq)
        chains = []
        for segment, overlay in parts:
            chain = overlay.saved
            if overlay.unsaved is not None:
                chain = self._save(segment, overlay)
            chains.append([segment.name, *(delta.name for delta in chain)])
        contents = {name for chain in chains for name in chain}
        files = {self.packs.get(name, name) for name in contents}
        out.ascending(sorted(_number(name) for name in files - contents))
        out.uint(len(chains))
        for names in chains:
            out.uint(len(names) - 1)
            for name in names:
                out.uint(_number(name))
        self.pending = self.names.new(PENDING)
        self.directory.write(self.pending, frame(MAGIC, out))
        self.created.append(self.pending)
        self.directory.sync([*files, self.pending])
        return Commit(generation, next_seq, tuple(parts), frozenset(files), self.packs)

    def pack(self, commit: Commit) -> Commit:
        """Prepare a commit again with the content of all its files in one, as it is: nothing is decoded."""
        files = _Files(self.directory, (name for name in commit.files if name.startswith(PACK)))
        names = [s.name for s, _ in commit.parts] + [d.name for _, o in commit.parts for d in o.saved]
        out = Writer()
        out.uint(len(names))
        for name in names:
            out.text(name)
            out.blob(files.read(name))
        pack = self.names.new(PACK)
        self.directory.write(pack, frame(PACK_MAGIC, out))
        self.created.append(pack)
        self.packs = {**self.packs, **dict.fromkeys(names, pack)}
        return self.prepare(commit.generation, commit.next_seq, commit.parts)

    def _save(self, segment: Segment, overlay: Overlay) -> tuple[Delta, ...]:
        kept, docs = overlay.next_delta()
        name = self.names.new(OVERLAY)
        self.directory.write(name, overlay.encode(segment, docs))
        self.created.append(name)
        chain = (*kept, Delta(name, tuple(docs)))
        overlay.saved, overlay.unsaved = chain, None
        return chain

    def publish(self, commit: Commit) -> None:
        self.directory.rename(self.pending, commit.manifest)

    def keep(self) -> None:
        for overlay, chain in self._saved:
            overlay.saved, overlay.unsaved = chain, None

    def discard(self) -> None:
        """Remove what this transaction wrote. Deleting never fails."""
        for name in self.created:
            self.directory.delete(name)


class _Files:
    """The content of files by name, also of those that are in one of ``packs`` now."""

    def __init__(self, directory: Directory, packs: Iterable[str]) -> None:
        self.directory = directory
        self.packs: dict[str, str] = {}
        self._packed: dict[str, bytes] = {}
        for pack in packs:
            source = unframe(PACK_MAGIC, directory.read(pack))
            for _ in range(source.uint()):
                name = source.text()
                self.packs[name] = pack
                self._packed[name] = source.blob()
            source.done()

    def read(self, name: str) -> bytes:
        return self._packed[name] if name in self._packed else self.directory.read(name)


def load(directory: Directory, generation: int | None, summarise: Summarise) -> Commit:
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
    files = _Files(directory, [f"{PACK}-{number}" for number in source.ascending()])
    needed = set()
    parts = []
    for _ in range(source.uint()):
        size = source.uint()
        name = f"{SEGMENT}-{source.uint()}"
        segment = Segment.decode(name, files.read(name))
        segment.note_terms(summarise)
        needed.add(files.packs.get(name, name))
        overlay = Overlay()
        chain = []
        for _ in range(size):
            name = f"{OVERLAY}-{source.uint()}"
            overlay, docs = overlay.replay(segment, files.read(name))
            needed.add(files.packs.get(name, name))
            chain.append(Delta(name, docs))
        overlay.saved, overlay.unsaved = tuple(chain), None
        parts.append((segment, overlay))
    source.done()
    return Commit(generation, next_seq, tuple(parts), frozenset(needed), files.packs)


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
