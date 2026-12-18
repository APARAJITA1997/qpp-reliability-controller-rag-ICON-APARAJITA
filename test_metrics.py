import math

import pytest

from qpp_rag.evaluation.metrics import mrr_at_k, ndcg_at_k, recall_at_k


def test_mrr():
    assert mrr_at_k(["a", "b", "c"], {"c": 1}) == pytest.approx(1 / 3)
    assert mrr_at_k(["a", "b"], {"z": 1}) == 0.0
    assert mrr_at_k(["a"] * 10 + ["z"], {"z": 1}, k=10) == 0.0


def test_ndcg_perfect_and_partial():
    assert ndcg_at_k(["a", "b"], {"a": 1, "b": 1}) == pytest.approx(1.0)
    assert ndcg_at_k(["x", "a"], {"a": 1}) == pytest.approx(1 / math.log2(3))


def test_recall():
    assert recall_at_k(["a", "x"], {"a": 1, "b": 1}) == pytest.approx(0.5)
    assert recall_at_k(["a"], {}) == 0.0
