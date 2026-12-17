import pytest
from vectorvet.core import (dot, norm, euclidean, manhattan, cosine,
                            normalize, render_report)


def test_dot_norm():
    assert dot([1, 2, 3], [4, 5, 6]) == 32
    assert norm([3, 4]) == pytest.approx(5.0)


def test_distances():
    assert euclidean([0, 0], [3, 4]) == pytest.approx(5.0)
    assert manhattan([0, 0], [3, 4]) == pytest.approx(7.0)


def test_cosine():
    assert cosine([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine([1, 0], [-1, 0]) == pytest.approx(-1.0)


def test_normalize():
    n = normalize([3, 4])
    assert n == pytest.approx([0.6, 0.8])
    assert norm(n) == pytest.approx(1.0)


def test_length_mismatch():
    with pytest.raises(ValueError):
        dot([1, 2], [1])
    with pytest.raises(ValueError):
        euclidean([1], [1, 2])


def test_empty_and_zero_vector():
    with pytest.raises(ValueError):
        norm([])
    with pytest.raises(ValueError):
        cosine([0, 0], [1, 2])
    with pytest.raises(ValueError):
        normalize([0, 0])


def test_render_report():
    txt = render_report([1, 0], [0, 1])
    assert "cosine" in txt and "euclidean" in txt
