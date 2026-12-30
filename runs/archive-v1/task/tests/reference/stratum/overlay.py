"""The changeable state of a segment: deleted documents and new numbers, copied on write."""

from __future__ import annotations

from .api import StorageError
from .postings import Writer, frame, unframe
from .segment import Segment

MAGIC = b"SO"


class Overlay:
    """Once frozen (shared with a searcher, a commit or a merge) an overlay is copied before a change.

    ``file`` is the name of a file with exactly this content, if there is one.
    """

    def __init__(self) -> None:
        self.dead: set[int] = set()
        self.numbers: dict[str, dict[int, int | None]] = {}
        self.frozen = False
        self.file: str | None = None

    @property
    def empty(self) -> bool:
        return not self.dead and not self.numbers

    def live(self, segment: Segment) -> int:
        return len(segment) - len(self.dead)

    def is_live(self, doc: int) -> bool:
        return doc not in self.dead

    def freeze(self) -> Overlay:
        self.frozen = True
        return self

    def writable(self) -> Overlay:
        """An overlay with the same content that may be changed."""
        if not self.frozen:
            self.file = None
            return self
        other = Overlay()
        other.dead = set(self.dead)
        other.numbers = {name: dict(changes) for name, changes in self.numbers.items()}
        return other

    def number(self, segment: Segment, field: str, doc: int) -> int | None:
        changes = self.numbers.get(field)
        if changes is not None and doc in changes:
            return changes[doc]
        column = segment.numbers.get(field)
        return None if column is None else column[doc]

    def delete(self, doc: int) -> None:
        """Only for writable overlays."""
        self.dead.add(doc)
        for field in list(self.numbers):
            self._forget(field, doc)

    def set_number(self, segment: Segment, field: str, doc: int, value: int | None) -> None:
        """Only for writable overlays."""
        column = segment.numbers.get(field)
        if value == (None if column is None else column[doc]):
            self._forget(field, doc)
        else:
            self.numbers.setdefault(field, {})[doc] = value

    def _forget(self, field: str, doc: int) -> None:
        changes = self.numbers.get(field)
        if changes is not None:
            changes.pop(doc, None)
            if not changes:
                del self.numbers[field]

    def encode(self, segment: Segment) -> bytes:
        out = Writer()
        bitmap = 0
        for doc in self.dead:
            bitmap |= 1 << doc
        out.blob(bitmap.to_bytes((bitmap.bit_length() + 7) // 8, "little"))
        fields = list(segment.numbers)
        out.uint(len(self.numbers))
        for name, changes in sorted(self.numbers.items()):
            # A field that the segment has no column for is written by name.
            if name in fields:
                out.uint(fields.index(name) + 1)
            else:
                out.uint(0)
                out.text(name)
            out.uint(len(changes))
            previous = 0
            for doc, value in sorted(changes.items()):
                out.uint(doc - previous)
                previous = doc
                out.optional(value)
        return frame(MAGIC, out)

    @classmethod
    def decode(cls, name: str, segment: Segment, data: bytes) -> Overlay:
        source = unframe(MAGIC, data)
        overlay = cls()
        bitmap = int.from_bytes(source.blob(), "little")
        if bitmap.bit_length() > len(segment):
            raise StorageError("deletions do not fit the segment")
        overlay.dead = {doc for doc in range(bitmap.bit_length()) if bitmap >> doc & 1}
        fields = list(segment.numbers)
        for _ in range(source.uint()):
            index = source.uint()
            if index > len(fields):
                raise StorageError("numbers do not fit the segment")
            field = fields[index - 1] if index else source.text()
            changes = overlay.numbers[field] = {}
            doc = 0
            for _ in range(source.uint()):
                doc += source.uint()
                if doc >= len(segment):
                    raise StorageError("numbers do not fit the segment")
                changes[doc] = source.optional()
        source.done()
        overlay.file = name
        return overlay.freeze()
