import numpy as np
import pytest

from qpp_rag.evaluation.stats import cohen_d, holm, mcnemar, mean_ci, paired_wilcoxon, predictive_validity, rank_tertiles


def test_holm_matches_hand_calculation():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_mean_ci():
    m, lo, hi = mean_ci([1.0, 2.0, 3.0])
    assert m == 2.0
    assert hi - m == pytest.approx(1.96 * 1.0 / np.sqrt(3))


def test_paired_tests_handle_identical_inputs():
    assert paired_wilcoxon([1, 2, 3], [1, 2, 3]) == 1.0
    assert mcnemar([1, 0, 1], [1, 0, 1]) == 1.0


def test_tertiles_and_validity():
    assert sorted(np.bincount(rank_tertiles(range(9)))) == [3, 3, 3]
    out = predictive_validity(np.arange(30), np.arange(30))
    assert out["pearson_r"] == pytest.approx(1.0)
    assert out["tertile_accuracy"] == 1.0


def test_cohen_d_sign():
    assert cohen_d([3, 4, 5], [0, 1, 2]) > 0
