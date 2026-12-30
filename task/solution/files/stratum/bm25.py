"""The two BM25 formulas."""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import repeat
from operator import add, mul, truediv

from .api import K1, B


def idf(documents: int, document_frequency: int) -> float:
    return math.log(1 + (documents - document_frequency + 0.5) / (document_frequency + 0.5))


def norm(frequency: int, length: int, average: float) -> float:
    return frequency * (K1 + 1) / (frequency + K1 * (1 - B + B * length / average))


def best_norm(frequencies: Sequence[int], lengths: Sequence[int], average: float) -> float:
    """The greatest `norm` of the pairs, rounding aside; the loop over them runs inside built-ins."""
    of_lengths = map(mul, repeat(K1 * B / average), lengths)
    least = min(map(truediv, map(add, repeat(K1 * (1 - B)), of_lengths), frequencies))
    return float((K1 + 1) / (1 + least))
