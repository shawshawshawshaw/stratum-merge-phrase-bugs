"""Merge handles and the merging of segments: postings and columns are remapped, nothing is analysed."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from .analysis import Analyse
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
        self.inputs = [(segment, overlay.freeze()) for segment, overlay in inputs]
        self.names = tuple(segment.name for segment, _ in inputs)
        self.open = True
        self.done = False
        self.output: Segment | None = None  # stays None if nothing was live
        self.origin: Origin = []
        self._write = write

    def run(self) -> None:
        if not self.open:
            raise MergeError("the merge is not open")
        if self.done:
            raise MergeError("the merge has already run")
        segment, origin = merge_segments(self.inputs)
        if len(segment):
            self._write(segment)
            self.output = segment
        self.origin = origin
        self.done = True

    def reconcile(self, current: Sequence[Overlay], analyse: Analyse) -> Overlay:
        """What happened to the inputs since `begin_merge`, as an overlay of the output."""
        overlay = Overlay()
        output = self.output
        if output is None:
            return overlay
        for doc, (index, old) in enumerate(self.origin):
            segment, then = self.inputs[index]
            now = current[index]
            if not now.is_live(old):
                overlay.delete(output, doc, analyse)
            elif now is not then:
                for field in then.numbers.keys() | now.numbers.keys():
                    if (value := now.number(segment, field, old)) is not None:
                        overlay.set_number(output, field, doc, value)
        return overlay


def merge_segments(parts: Sequence[Part]) -> tuple[Segment, Origin]:
    """One segment with the live documents of ``parts``, in insertion order, and their current numbers."""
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
    return Segment(keys, seqs, stored, numbers, lengths, terms, keywords), origin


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
