"""The two BM25 formulas."""

from __future__ import annotations

import math

from .api import K1, B


def idf(documents: int, document_frequency: int) -> float:
    return math.log(1 + (documents - document_frequency + 0.5) / (document_frequency + 0.5))


def norm(frequency: int, length: int, average: float) -> float:
    return frequency * (K1 + 1) / (frequency + K1 * (1 - B + B * length / average))
