"""The changeable state of a segment: deleted documents and new numbers, copied on write."""

from __future__ import annotations

from .analysis import Analyse
from .api import StorageError
from .codec import Writer, frame, unframe
from .segment import Segment

MAGIC = b"SO"


class Overlay:
    """Once frozen (shared with a searcher, a commit or a merge) an overlay is copied before a change.

    ``removed_frequencies`` and ``removed_lengths`` are what the deleted documents had, to be taken off the
    statistics of the segment; they follow from ``dead`` and are not written to the file.
    ``file`` is the name of a file with exactly this content, if there is one.
    """

    def __init__(self) -> None:
        self.dead: set[int] = set()
        self.numbers: dict[str, dict[int, int | None]] = {}
        self.removed_frequencies: dict[tuple[str, str], int] = {}  # documents by (field, term)
        self.removed_lengths: dict[str, tuple[int, int]] = {}  # documents and their total length by field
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
        other.removed_frequencies = dict(self.removed_frequencies)
        other.removed_lengths = dict(self.removed_lengths)
        other.numbers = {name: dict(changes) for name, changes in self.numbers.items()}
        return other

    def number(self, segment: Segment, field: str, doc: int) -> int | None:
        changes = self.numbers.get(field)
        if changes is not None and doc in changes:
            return changes[doc]
        column = segment.numbers.get(field)
        return None if column is None else column[doc]

    def delete(self, segment: Segment, doc: int, analyse: Analyse) -> None:
        """Only for writable overlays and live documents. The stored values tell which terms it had."""
        self.dead.add(doc)
        for field in list(self.numbers):
            self._forget(field, doc)
        analysed = analyse(segment.values(doc))
        for field, terms in analysed.terms.items():
            for term in terms:
                self.removed_frequencies[field, term] = self.removed_frequencies.get((field, term), 0) + 1
        for field, length in analysed.lengths.items():
            count, total = self.removed_lengths.get(field, (0, 0))
            self.removed_lengths[field] = (count + 1, total + length)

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
        bitmap = bytearray(max(self.dead) // 8 + 1 if self.dead else 0)
        for doc in self.dead:
            bitmap[doc // 8] |= 1 << doc % 8
        out.blob(bytes(bitmap))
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
    def decode(cls, name: str, segment: Segment, data: bytes, analyse: Analyse) -> Overlay:
        source = unframe(MAGIC, data)
        overlay = cls()
        for index, byte in enumerate(source.blob()):
            for bit in range(8):
                if byte >> bit & 1:
                    doc = 8 * index + bit
                    if doc >= len(segment):
                        raise StorageError("deletions do not fit the segment")
                    overlay.delete(segment, doc, analyse)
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
