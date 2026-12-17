"""Pure-python vector utilities: distance, norm, cosine, and normalization."""
from __future__ import annotations

import math
from typing import Iterable, List, Sequence

__all__ = ["dot", "norm", "euclidean", "manhattan", "cosine", "normalize",
           "render_report"]


def _vec(v: Iterable[float], name: str = "vector") -> List[float]:
    out = [float(x) for x in v]
    if not out:
        raise ValueError(f"{name} must not be empty")
    return out


def dot(a: Iterable[float], b: Iterable[float]) -> float:
    a, b = _vec(a, "a"), _vec(b, "b")
    if len(a) != len(b):
        raise ValueError("vectors must have equal length")
    return sum(x * y for x, y in zip(a, b))


def norm(v: Iterable[float]) -> float:
    return math.sqrt(sum(x * x for x in _vec(v)))


def euclidean(a: Iterable[float], b: Iterable[float]) -> float:
    a, b = _vec(a, "a"), _vec(b, "b")
    if len(a) != len(b):
        raise ValueError("vectors must have equal length")
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def manhattan(a: Iterable[float], b: Iterable[float]) -> float:
    a, b = _vec(a, "a"), _vec(b, "b")
    if len(a) != len(b):
        raise ValueError("vectors must have equal length")
    return sum(abs(x - y) for x, y in zip(a, b))


def cosine(a: Iterable[float], b: Iterable[float]) -> float:
    na, nb = norm(a), norm(b)
    if na == 0 or nb == 0:
        raise ValueError("cosine undefined for zero vector")
    return dot(a, b) / (na * nb)


def normalize(v: Iterable[float]) -> List[float]:
    n = norm(v)
    if n == 0:
        raise ValueError("cannot normalize zero vector")
    return [x / n for x in _vec(v)]


def render_report(a: Sequence[float], b: Sequence[float]) -> str:
    lines = ["VectorVet Report", "=" * 32]
    lines.append(f"a            : {list(a)}")
    lines.append(f"b            : {list(b)}")
    lines.append(f"euclidean    : {euclidean(a, b):.4f}")
    lines.append(f"manhattan    : {manhattan(a, b):.4f}")
    lines.append(f"cosine       : {cosine(a, b):.4f}")
    lines.append(f"norm(a)      : {norm(a):.4f}")
    return "\n".join(lines)
