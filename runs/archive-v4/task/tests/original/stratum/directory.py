"""An in-memory directory that behaves like a disk: writes are lost in a crash unless synced."""

from __future__ import annotations

from collections.abc import Iterable

from .api import StorageError


class Directory:
    """Files are written once and never changed.

    ``written`` counts the bytes of all successful writes, ``operations`` all calls of `write`,
    `sync`, `rename`, `delete` and `read`.
    """

    def __init__(self) -> None:
        self._files: dict[str, bytes] = {}
        self._durable: set[str] = set()
        self._countdown: int | None = None
        self.written = 0
        self.operations = 0

    def fail_after(self, count: int | None) -> None:
        """Let ``count`` calls of `write`, `sync` and `rename` succeed and the next one fail, once.

        None switches the failure off. `read`, `delete` and `names` are neither counted nor do they fail.
        """
        self._countdown = count

    def crash(self) -> Directory:
        """Return what a machine that lost power now would find: the synced files."""
        after = Directory()
        after._files = {name: self._files[name] for name in self._files if name in self._durable}
        after._durable = set(after._files)
        return after

    def names(self) -> list[str]:
        return sorted(self._files)

    def read(self, name: str) -> bytes:
        self.operations += 1
        if name not in self._files:
            raise StorageError(f"no such file: {name}")
        return self._files[name]

    def write(self, name: str, data: bytes) -> None:
        """Create a file. It survives a crash only after `sync`. An existing name is refused."""
        self._step(f"write {name}")
        if name in self._files:
            raise StorageError(f"file exists: {name}")
        self._files[name] = bytes(data)
        self.written += len(data)

    def sync(self, names: Iterable[str]) -> None:
        """Make files durable."""
        wanted = list(names)
        self._step("sync")
        for name in wanted:
            if name not in self._files:
                raise StorageError(f"no such file: {name}")
        self._durable.update(wanted)

    def rename(self, old: str, new: str) -> None:
        """Rename a file in one step. A synced file is durable under its new name at once."""
        self._step(f"rename {old}")
        if old not in self._files:
            raise StorageError(f"no such file: {old}")
        if new in self._files:
            raise StorageError(f"file exists: {new}")
        self._files[new] = self._files.pop(old)
        if old in self._durable:
            self._durable.remove(old)
            self._durable.add(new)

    def delete(self, name: str) -> None:
        """Remove a file, durably. A missing file is ignored."""
        self.operations += 1
        self._files.pop(name, None)
        self._durable.discard(name)

    def _step(self, what: str) -> None:
        self.operations += 1
        if self._countdown is None:
            return
        if self._countdown == 0:
            self._countdown = None
            raise StorageError(f"no space left on device: {what}")
        self._countdown -= 1
