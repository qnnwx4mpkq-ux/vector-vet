import pytest
from vectorvet.search import topk_cosine, nearest_euclidean


VECS = [[1, 0], [0, 1], [0.9, 0.1], [-1, 0]]


def test_topk_cosine_ordering():
    res = topk_cosine([1, 0], VECS, k=2)
    assert [i for i, _ in res] == [0, 2]
    assert res[0][1] >= res[1][1]


def test_topk_bad_k():
    with pytest.raises(ValueError):
        topk_cosine([1, 0], VECS, k=0)


def test_topk_skips_zero_vectors():
    res = topk_cosine([1, 0], [[0, 0], [1, 0]], k=2)
    assert len(res) == 1 and res[0][0] == 1


def test_nearest_euclidean():
    idx, dist = nearest_euclidean([1, 1], VECS)
    assert idx == 2
    assert dist >= 0

    with pytest.raises(ValueError):
        nearest_euclidean([1, 0], [])
