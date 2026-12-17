"""Top-k nearest-neighbour search helpers added after initial release."""
from __future__ import annotations

from typing import List, Tuple

from .core import cosine, euclidean, norm


def topk_cosine(query: List[float], vectors: List[List[float]], k: int) -> List[Tuple[int, float]]:
    """Return the (index, score) of the k most cosine-similar vectors."""
    if k < 1:
        raise ValueError("k must be >= 1")
    qn = norm(query)
    scored = []
    for i, v in enumerate(vectors):
        if qn == 0 or norm(v) == 0:
            continue
        scored.append((i, cosine(query, v)))
    scored.sort(key=lambda t: (-t[1], t[0]))
    return scored[:k]


def nearest_euclidean(query: List[float], vectors: List[List[float]]) -> Tuple[int, float]:
    """Return the (index, distance) of the single closest vector."""
    if not vectors:
        raise ValueError("vectors must not be empty")
    dists = [(i, euclidean(query, v)) for i, v in enumerate(vectors)]
    return min(dists, key=lambda t: (t[1], t[0]))
