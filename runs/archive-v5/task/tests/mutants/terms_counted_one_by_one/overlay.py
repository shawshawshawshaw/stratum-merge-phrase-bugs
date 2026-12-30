"""The changeable state of a segment: deleted documents, new numbers and what to take off the statistics;
and how it is kept in files, each of which holds what changed in some documents."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from .analysis import Summarise
from .api import StorageError
from .blocks import RANGE
from .codec import Writer, frame, unframe
from .pmap import IntMap
from .segment import Segment

MAGIC = b"SO"

_NONE = object()  # in `Overlay.numbers`: the number was removed

type Log = tuple[int, Log] | None
"""Documents, the latest first; extending it leaves the old one as it is."""


def _one_more(count: int | None) -> int:
    return (count or 0) + 1


@dataclass(frozen=True)
class Delta:
    """A file and the documents whose changes are in it."""

    name: str
    docs: tuple[int, ...]


@dataclass
class Overlay:
    """The content never changes: `delete` and `set_number` return a new overlay, which shares all but a few
    paths of its maps with this one, so that searchers, commits and merges simply keep the one they saw.

    ``removed`` and ``lengths`` follow from the deleted documents and are not written to files. ``saved`` are
    the files that have the content, in the order to read them, but for the documents in ``unsaved``.
    """

    dead: IntMap[int] = field(default_factory=IntMap)  # range -> bits of the deleted documents
    dead_count: int = 0
    numbers: dict[str, IntMap[object]] = field(default_factory=dict)  # field -> document -> new number
    removed: IntMap[int] = field(default_factory=IntMap)  # term number -> deleted documents that have it
    lengths: dict[str, tuple[int, int]] = field(default_factory=dict)  # deleted documents and their length
    saved: tuple[Delta, ...] = ()
    unsaved: Log = None

    def live(self, segment: Segment) -> int:
        return len(segment) - self.dead_count

    def is_live(self, doc: int) -> bool:
        return not self.dead.get(doc // RANGE, 0) >> doc % RANGE & 1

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
        removed = self.removed
        for term in terms:
            removed = removed.update((term,), _one_more)
        return replace(
            self,
            dead=self.dead.set(r, self.dead.get(r, 0) | 1 << doc % RANGE),
            dead_count=self.dead_count + 1,
            removed=removed,
            lengths=lengths,
            unsaved=(doc, self.unsaved),
        )

    def set_number(self, segment: Segment, field: str, doc: int, value: int | None) -> Overlay:
        """This overlay itself if the document has that number already."""
        if value == self.number(segment, field, doc):
            return self
        return replace(self, numbers=self._with_number(field, doc, value), unsaved=(doc, self.unsaved))

    def _with_number(self, field: str, doc: int, value: int | None) -> dict[str, IntMap[object]]:
        changes = self.numbers.get(field, IntMap()).set(doc, _NONE if value is None else value)
        return {**self.numbers, field: changes}

    # Files

    def next_delta(self) -> tuple[tuple[Delta, ...], list[int]]:
        """The files to keep and the documents for one more, when something is unsaved. The new file takes in
        the last ones as long as they have less than twice its documents. So every file has at least twice as
        many as the one after it: there are at most 1 + log2(n) files, and a change is written again only when
        the file that holds it grows by half."""
        docs = set()
        log = self.unsaved
        while log is not None:
            doc, log = log
            docs.add(doc)
        kept = list(self.saved)
        while kept and len(kept[-1].docs) < 2 * len(docs):
            docs.update(kept.pop().docs)
        return tuple(kept), sorted(docs)

    def encode(self, segment: Segment, docs: Sequence[int]) -> bytes:
        """What is now true of ``docs``: per document 0 if it is deleted, else a bit for every number field
        that it was given a value in, followed by these values."""
        out = Writer()
        out.uint(len(docs))
        maps = [self.numbers.get(name) for name in segment.numbers]
        previous = 0
        for doc in docs:
            out.uint(doc - previous)
            previous = doc
            mask = 0
            values = []
            if self.is_live(doc):
                for bit, changes in enumerate(maps):
                    value = None if changes is None else changes.get(doc, None)
                    if value is not None:
                        mask |= 1 << bit
                        values.append(value if isinstance(value, int) else None)
            out.uint(mask)
            for number in values:
                out.optional(number)
        return frame(MAGIC, out)

    def replay(self, segment: Segment, data: bytes, summarise: Summarise) -> tuple[Overlay, tuple[int, ...]]:
        """This overlay with the changes of one file, and the documents of the file."""
        source = unframe(MAGIC, data)
        overlay = self
        docs = []
        doc = 0
        fields = list(segment.numbers)
        for _ in range(source.uint()):
            doc += source.uint()
            mask = source.uint()
            if doc >= len(segment) or mask >> len(fields):
                raise StorageError("changes do not fit the segment")
            docs.append(doc)
            if not mask and overlay.is_live(doc):
                overlay = overlay.delete(segment, doc, summarise)
            for bit, name in enumerate(fields):
                if mask >> bit & 1:
                    # Recorded even if it is the number of the segment: a later file may list the document.
                    numbers = overlay._with_number(name, doc, source.optional())
                    overlay = replace(overlay, numbers=numbers)
        source.done()
        return overlay, tuple(docs)
