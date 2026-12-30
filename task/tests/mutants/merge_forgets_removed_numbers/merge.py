"""Merge handles and the merging of segments: postings and columns are remapped, no live value is analysed."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from .analysis import Summarise
from .api import MergeError
from .blocks import RANGE
from .overlay import Overlay
from .postings import TermPostings
from .segment import KeywordColumn, Segment

Part = tuple[Segment, Overlay]
Origin = list[tuple[int, int]]
"""For every document of a merged segment: number of the input and document number there."""


class Merge:
    """A started merge. ``inputs`` is the picture of the segments at `begin_merge`."""

    def __init__(self, inputs: Sequence[Part], write: Callable[[Segment], None]) -> None:
        self.inputs = list(inputs)
        self.names = tuple(segment.name for segment, _ in inputs)
        self._numbers = {name: number for number, name in enumerate(self.names)}
        self._changes: set[tuple[int, int]] = set()  # input and document, deleted or renumbered since
        self.open = True
        self.done = False
        self.output: Segment | None = None  # stays None if nothing was live
        self._moved: list[dict[int, int]] = []  # per input, document there to document of the output
        self._write = write

    def run(self) -> None:
        if not self.open:
            raise MergeError("the merge is not open")
        if self.done:
            raise MergeError("the merge has already run")
        segment, moved = merge_segments(self.inputs)
        if len(segment):
            self._write(segment)
            self.output = segment
        self._moved = moved
        self.done = True

    def note(self, name: str, doc: int) -> None:
        """A document of the segment ``name`` was deleted or given a number."""
        number = self._numbers.get(name)
        if number is not None:
            self._changes.add((number, doc))

    def reconcile(self, current: Sequence[Overlay], summarise: Summarise) -> Overlay:
        """What happened to the inputs since `begin_merge`, as an overlay of the output. The work depends on
        the number of changed documents, not on the size of the segments."""
        overlay = Overlay()
        output = self.output
        if output is None:
            return overlay
        for number, old in self._changes:
            doc = self._moved[number][old]
            segment = self.inputs[number][0]
            now = current[number]
            if not now.is_live(old):
                overlay = overlay.delete(output, doc, summarise)
            else:
                for field in now.numbers:
                    if now.number(segment, field, old) is None:
                        continue
                    overlay = overlay.set_number(output, field, doc, now.number(segment, field, old))
        return overlay


def merge_segments(parts: Sequence[Part]) -> tuple[Segment, list[dict[int, int]]]:
    """One segment with the live documents of ``parts``, in insertion order, and their current numbers; and
    per part where its documents went."""
    order = sorted(
        (segment.seqs[doc], index, doc)
        for index, (segment, overlay) in enumerate(parts)
        for doc in range(len(segment))
        if overlay.is_live(doc)
    )
    origin = [(index, doc) for _, index, doc in order]
    moved: list[dict[int, int]] = [{} for _ in parts]
    for new, (index, old) in enumerate(origin):
        moved[index][old] = new
    segments = [segment for segment, _ in parts]

    def names(columns: Sequence[dict[str, object]]) -> list[str]:
        return list(dict.fromkeys(name for column in columns for name in column))

    stored = {}
    for name in names([dict(s.stored) for s in segments]):
        stored[name] = [segments[i].stored[name][d] if name in segments[i].stored else () for i, d in origin]
    numbers = {}
    for name in names([dict(s.numbers) for s in segments]):
        numbers[name] = [parts[i][1].number(segments[i], name, d) for i, d in origin]
    lengths = {}
    terms: dict[str, dict[str, TermPostings]] = {}
    for name in names([dict(s.lengths) for s in segments]):
        lengths[name] = [
            segments[i].lengths[name][d] if name in segments[i].lengths else 0 for i, d in origin
        ]
        terms[name] = _merge_terms(name, segments, moved, lengths[name])
    keywords = {
        name: _merge_keywords(name, segments, origin) for name in names([dict(s.keywords) for s in segments])
    }
    keys = [segments[i].keys[d] for i, d in origin]
    seqs = [seq for seq, _, _ in order]
    return Segment(keys, seqs, stored, numbers, lengths, terms, keywords), moved


def _merge_terms(
    field: str, segments: Sequence[Segment], moved: Sequence[dict[int, int]], lengths: Sequence[int]
) -> dict[str, TermPostings]:
    """Decode every block that has a document to keep, once, and build the blocks anew."""
    gathered: dict[str, dict[int, list[int]]] = {}
    for segment, new_of in zip(segments, moved, strict=True):
        wanted = {old // RANGE for old in new_of}
        for term, info in segment.terms.get(field, {}).items():
            for r in info.blocks.ranges:
                if r not in wanted:
                    continue
                for old, positions in info.blocks.decode(r).items():
                    if old in new_of:
                        gathered.setdefault(term, {})[new_of[old]] = positions
    return {term: TermPostings.build(found, lengths) for term, found in gathered.items()}


def _merge_keywords(field: str, segments: Sequence[Segment], origin: Origin) -> KeywordColumn:
    used: list[set[int]] = [set() for _ in segments]
    for index, doc in origin:
        if field in segments[index].keywords:
            used[index].update(segments[index].keywords[field].ords[doc])
    values = sorted({segments[i].keywords[field].values[o] for i, ords in enumerate(used) for o in ords})
    ordinal = {value: number for number, value in enumerate(values)}
    remap = [{o: ordinal[segments[i].keywords[field].values[o]] for o in ords} for i, ords in enumerate(used)]
    column = [
        tuple(remap[i][o] for o in segments[i].keywords[field].ords[d])
        if field in segments[i].keywords
        else ()
        for i, d in origin
    ]
    return KeywordColumn(values, column)
