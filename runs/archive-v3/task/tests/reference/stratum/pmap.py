"""An immutable map from non-negative integers: a 32-way tree of tuples, changed by copying paths."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable, Iterator, Sequence
from typing import Any

_BITS = 5
_WIDTH = 1 << _BITS
_MASK = _WIDTH - 1
_EMPTY: tuple[Any, ...] = (None,) * _WIDTH


class IntMap[V]:
    """A value of None means that there is none. Old versions stay as they are and share what is equal."""

    __slots__ = ("_root", "_shift")

    def __init__(self, root: tuple[Any, ...] = _EMPTY, shift: int = 0) -> None:
        self._root = root
        self._shift = shift  # bits of a key below the slot of the root

    def __bool__(self) -> bool:
        return self._root is not _EMPTY

    def get[D](self, key: int, default: D) -> V | D:
        shift = self._shift
        if key >> shift >= _WIDTH:
            return default
        node: Any = self._root
        while shift:
            node = node[(key >> shift) & _MASK]
            if node is None:
                return default
            shift -= _BITS
        value: V | None = node[key & _MASK]
        return default if value is None else value

    def set(self, key: int, value: V) -> IntMap[V]:
        return self.update((key,), lambda _: value)

    def update(self, keys: Sequence[int], change: Callable[[V | None], V]) -> IntMap[V]:
        """``change(old)`` at each of the ascending ``keys``; a node on the way to several is copied once."""
        if not keys:
            return self
        root, shift = self._root, self._shift
        while keys[-1] >> shift >= _WIDTH:
            root = (root, *_EMPTY[1:])
            shift += _BITS
        return IntMap(_update(root, shift, keys, 0, len(keys), change), shift)

    def items(self) -> Iterator[tuple[int, V]]:
        """In ascending order of the keys; costs in proportion to their number, not to their size."""
        return _items(self._root, self._shift, 0)


def _update(
    node: tuple[Any, ...] | None,
    shift: int,
    keys: Sequence[int],
    start: int,
    end: int,
    change: Callable[[Any], Any],
) -> tuple[Any, ...]:
    new = list(node or _EMPTY)
    if not shift:
        for index in range(start, end):
            slot = keys[index] & _MASK
            new[slot] = change(new[slot])
    while shift and start < end:
        high = keys[start] >> shift
        stop = bisect_left(keys, (high + 1) << shift, start, end)
        new[high & _MASK] = _update(new[high & _MASK], shift - _BITS, keys, start, stop, change)
        start = stop
    return tuple(new)


def _items(node: tuple[Any, ...], shift: int, base: int) -> Iterator[tuple[int, Any]]:
    for slot, child in enumerate(node):
        if child is not None:
            if shift:
                yield from _items(child, shift - _BITS, base | slot << shift)
            else:
                yield base | slot, child
