import numpy as np
import pytest

from qpp_rag.controller import UnifiedController

CFG = {
    "candidates": ["random_forest"],
    "model_params": {"random_forest": {"n_estimators": 50}},
    "cv_folds": 3,
    "cv_seeds": [0, 1],
    "lower_percentile": 33,
    "upper_percentile": 66,
    "depth": {"low": 50, "mid": 30, "high": 20},
    "weight": {"low": 0.25, "mid": 0.55, "high": 0.80},
}


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 13))
    y = np.clip(0.5 + 0.3 * X[:, 0] + 0.05 * rng.normal(size=300), 0, 1)
    return UnifiedController(CFG).fit(X[:200], y[:200], X[200:250]), X, y


def test_scores_are_normalised(fitted):
    ctrl, X, _ = fitted
    s = ctrl.score(X)
    assert s.min() >= 0.0 and s.max() <= 1.0


def test_thresholds_follow_validation_percentiles(fitted):
    ctrl, X, _ = fitted
    s_val = ctrl.score(X[200:250])
    assert ctrl.tau1 == pytest.approx(np.percentile(s_val, 33))
    assert ctrl.tau2 == pytest.approx(np.percentile(s_val, 66))
    assert ctrl.tau1 <= ctrl.tau2


def test_controller_learns_signal(fitted):
    ctrl, X, y = fitted
    assert np.corrcoef(ctrl.predict(X[250:]), y[250:])[0, 1] > 0.8


def test_decision_rules():
    ctrl = UnifiedController(CFG)
    ctrl.tau1, ctrl.tau2 = 0.3, 0.6
    low = ctrl.decide(0.1, ["aspirin"])
    assert (low.regime, low.k, low.g, low.weight, low.entities) == ("low", 50, 1, 0.25, ["aspirin"])
    assert ctrl.decide(0.1, []).g == 0  # no graph entity, no expansion
    mid = ctrl.decide(0.3, ["aspirin"])
    assert (mid.regime, mid.k, mid.g, mid.weight) == ("mid", 30, 0, 0.55)
    high = ctrl.decide(0.6, ["aspirin"])
    assert (high.regime, high.k, high.g, high.weight) == ("high", 20, 0, 0.80)


def test_ablations():
    ctrl = UnifiedController(CFG)
    ctrl.tau1, ctrl.tau2 = 0.3, 0.6
    assert ctrl.decide(0.1, ["x"], ablate="k").k == 20
    assert ctrl.decide(0.1, ["x"], ablate="g").g == 0
    assert ctrl.decide(0.1, ["x"], ablate="lambda").weight is None
