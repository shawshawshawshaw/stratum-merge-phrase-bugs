"""Documents that are not in a segment yet, in insertion order."""

from __future__ import annotations

from .segment import Document, Segment, SegmentBuilder


class Buffer:
    def __init__(self, builder: SegmentBuilder) -> None:
        self._builder = builder
        self._documents: dict[str, Document] = {}
        self._view: Segment | None = None

    def __len__(self) -> int:
        return len(self._documents)

    def __contains__(self, key: object) -> bool:
        return key in self._documents

    def add(self, document: Document) -> None:
        self._documents.pop(document.key, None)
        self._documents[document.key] = document
        self._view = None

    def remove(self, key: str) -> bool:
        if self._documents.pop(key, None) is None:
            return False
        self._view = None
        return True

    def set_number(self, key: str, field: str, value: int | None) -> None:
        numbers = self._documents[key].numbers
        if value is None:
            numbers.pop(field, None)
        else:
            numbers[field] = value
        self._view = None

    def clear(self) -> None:
        self._documents = {}
        self._view = None

    def view(self) -> Segment:
        """The buffer as a segment in memory. The result stays as it is when the buffer changes."""
        if self._view is None:
            self._view = self._builder.build(list(self._documents.values()))
        return self._view

    def build_with(self, document: Document) -> Segment:
        """The segment the buffer would become after `add`, without changing the buffer."""
        documents = [d for key, d in self._documents.items() if key != document.key]
        documents.append(document)
        return self._builder.build(documents)
