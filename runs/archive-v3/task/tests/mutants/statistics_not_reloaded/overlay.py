"""The changeable state of a segment: deleted documents, new numbers and what to take off the statistics."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field, replace

from .analysis import Summarise
from .api import StorageError
from .blocks import RANGE
from .codec import Writer, frame, unframe
from .pmap import IntMap
from .segment import Segment

MAGIC = b"SO"

_NONE = object()  # in `Overlay.numbers`: the number was removed


def _one_more(count: int | None) -> int:
    return (count or 0) + 1


@dataclass
class Overlay:
    """Never changes: `delete` and `set_number` return a new overlay, which shares all but a few paths of
    its maps with this one, so that searchers, commits and merges simply keep the one they saw.

    ``removed`` and ``lengths`` follow from the deleted documents and are not written to the file.
    ``file`` is the name of a file with this content, if there is one.
    """

    dead: IntMap[int] = field(default_factory=IntMap)  # range -> bits of the deleted documents
    dead_count: int = 0
    numbers: dict[str, IntMap[object]] = field(default_factory=dict)  # field -> document -> new number
    removed: IntMap[int] = field(default_factory=IntMap)  # term number -> deleted documents that have it
    lengths: dict[str, tuple[int, int]] = field(default_factory=dict)  # deleted documents and their length
    file: str | None = None

    @property
    def empty(self) -> bool:
        return not self.dead_count and not self.numbers

    def live(self, segment: Segment) -> int:
        return len(segment) - self.dead_count

    def is_live(self, doc: int) -> bool:
        return not self.dead.get(doc // RANGE, 0) >> doc % RANGE & 1

    def dead_docs(self) -> Iterator[int]:
        for r, mask in self.dead.items():
            for bit in range(RANGE):
                if mask >> bit & 1:
                    yield RANGE * r + bit

    def number(self, segment: Segment, field: str, doc: int) -> int | None:
        changes = self.numbers.get(field)
        if changes is not None:
            value = changes.get(doc, None)
            if value is not None:
                return value if isinstance(value, int) else None
        column = segment.numbers.get(field)
        return None if column is None else column[doc]

    def changed(self, field: str) -> dict[int, int | None]:
        """The documents that were given a number in the field, with the number they have."""
        changes = self.numbers.get(field)
        if changes is None:
            return {}
        return {doc: value if isinstance(value, int) else None for doc, value in changes.items()}

    def delete(self, segment: Segment, doc: int, summarise: Summarise) -> Overlay:
        """Only for a live document. Its stored values tell which terms it had."""
        terms: list[int] = []
        lengths = dict(self.lengths)
        for name, found, length in summarise(segment.values(doc)):
            terms.extend(map(segment.term_numbers[name].__getitem__, found))
            count, total = lengths.get(name, (0, 0))
            lengths[name] = (count + 1, total + length)
        terms.sort()
        r = doc // RANGE
        return replace(
            self,
            dead=self.dead.set(r, self.dead.get(r, 0) | 1 << doc % RANGE),
            dead_count=self.dead_count + 1,
            removed=self.removed.update(terms, _one_more),
            lengths=lengths,
            file=None,
        )

    def set_number(self, segment: Segment, field: str, doc: int, value: int | None) -> Overlay:
        """This overlay itself if the document has that number already."""
        if value == self.number(segment, field, doc):
            return self
        changes = self.numbers.get(field, IntMap()).set(doc, _NONE if value is None else value)
        return replace(self, numbers={**self.numbers, field: changes}, file=None)

    def encode(self, segment: Segment) -> bytes:
        out = Writer()
        bitmap = bytearray((len(segment) + RANGE - 1) // RANGE * RANGE // 8)
        for r, mask in self.dead.items():
            bitmap[r * RANGE // 8 : (r + 1) * RANGE // 8] = mask.to_bytes(RANGE // 8, "little")
        out.blob(bytes(bitmap.rstrip(b"\0")))
        fields = list(segment.numbers)
        out.uint(len(self.numbers))
        for name in sorted(self.numbers):
            # A field that the segment has no column for is written by name.
            if name in fields:
                out.uint(fields.index(name) + 1)
            else:
                out.uint(0)
                out.text(name)
            changes = [(doc, value) for doc, value in self.changed(name).items() if self.is_live(doc)]
            out.uint(len(changes))
            previous = 0
            for doc, value in changes:
                out.uint(doc - previous)
                previous = doc
                out.optional(value)
        return frame(MAGIC, out)

    @classmethod
    def decode(cls, name: str, segment: Segment, data: bytes, summarise: Summarise) -> Overlay:
        source = unframe(MAGIC, data)
        overlay = cls()
        for index, byte in enumerate(source.blob()):
            for bit in range(8):
                if byte >> bit & 1:
                    doc = 8 * index + bit
                    if doc >= len(segment):
                        raise StorageError("deletions do not fit the segment")
                    overlay = overlay.delete(segment, doc, lambda _: ())
        fields = list(segment.numbers)
        for _ in range(source.uint()):
            index = source.uint()
            if index > len(fields):
                raise StorageError("numbers do not fit the segment")
            column = fields[index - 1] if index else source.text()
            doc = 0
            for _ in range(source.uint()):
                doc += source.uint()
                if doc >= len(segment):
                    raise StorageError("numbers do not fit the segment")
                overlay = overlay.set_number(segment, column, doc, source.optional())
        source.done()
        if not overlay.empty:  # numbers that were changed back leave nothing to refer to a file for
            overlay.file = name
        return overlay
