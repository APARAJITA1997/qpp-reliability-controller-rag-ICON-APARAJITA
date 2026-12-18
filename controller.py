"""The unified multi-output QPP controller (Sections 3.3 and 4.3).

A single regressor f_phi predicts MRR@10 from x(q). The prediction is
rescaled to s(q) in [0, 1] with the minimum and maximum training
predictions (Equation 3). Thresholds tau1 and tau2 are the 33rd and 66th
percentiles of the validation scores (Equations 4-5), and s(q) sets the
retrieval depth k(q), the KG trigger g(q) and the generation weight
lambda(q) (Equations 6-8).
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, field

import joblib
import numpy as np
from scipy.stats import pearsonr
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REGIMES = ("low", "mid", "high")


def make_regressor(name: str, params: dict | None = None, seed: int = 0):
    params = dict(params or {})
    if name == "random_forest":
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(random_state=seed, n_jobs=-1, **params)
    if name == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(random_state=seed, objective="reg:squarederror", **params)
    if name == "lightgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(random_state=seed, verbose=-1, **params)
    raise ValueError(f"Unknown regressor: {name}")


def make_pipeline(name: str, params: dict | None = None, seed: int = 0) -> Pipeline:
    # Equation (14): features standardised with training-fold statistics.
    return Pipeline([("scale", StandardScaler()), ("model", make_regressor(name, params, seed))])


@dataclass
class Decision:
    score: float
    regime: str
    k: int
    g: int
    weight: float
    entities: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class UnifiedController:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.candidates = list(cfg.get("candidates", ["random_forest", "xgboost", "lightgbm"]))
        self.model_params = cfg.get("model_params", {}) or {}
        self.depth = {r: int(cfg["depth"][r]) for r in REGIMES}
        self.weight = {r: float(cfg["weight"][r]) for r in REGIMES}
        self.lower_pct = float(cfg.get("lower_percentile", 33))
        self.upper_pct = float(cfg.get("upper_percentile", 66))
        self.model_name: str | None = None
        self.pipeline: Pipeline | None = None
        self.y_min = self.y_max = None
        self.tau1 = self.tau2 = None

    # ---------------- model selection and training ----------------
    def cross_validate(self, X: np.ndarray, y: np.ndarray) -> dict[str, dict]:
        """Five-fold CV repeated over several seeds; folds are formed per query."""
        folds = int(self.cfg.get("cv_folds", 5))
        seeds = list(self.cfg.get("cv_seeds", [0, 1, 2, 3, 4]))
        report = {}
        for name in self.candidates:
            try:
                make_regressor(name)
            except ImportError:
                warnings.warn(f"{name} is not installed; skipped")
                continue
            per_seed = []
            for seed in seeds:
                pred = np.zeros_like(y, dtype=float)
                for tr, te in KFold(folds, shuffle=True, random_state=seed).split(X):
                    pipe = make_pipeline(name, self.model_params.get(name), seed).fit(X[tr], y[tr])
                    pred[te] = pipe.predict(X[te])
                per_seed.append(float(pearsonr(pred, y)[0]))
            report[name] = {"pearson_mean": float(np.mean(per_seed)), "pearson_std": float(np.std(per_seed)), "per_seed": per_seed}
        if not report:
            raise RuntimeError("No candidate regressor is available")
        return report

    def fit(self, X_train, y_train, X_val, model_name: str | None = None, seed: int = 0) -> "UnifiedController":
        X_train, y_train, X_val = np.asarray(X_train, float), np.asarray(y_train, float), np.asarray(X_val, float)
        if model_name is None:
            report = self.cross_validate(X_train, y_train)
            model_name = max(report, key=lambda n: report[n]["pearson_mean"])
        self.model_name = model_name
        self.pipeline = make_pipeline(model_name, self.model_params.get(model_name), seed).fit(X_train, y_train)
        train_pred = self.pipeline.predict(X_train)
        self.y_min, self.y_max = float(train_pred.min()), float(train_pred.max())
        s_val = self.score(X_val)
        self.tau1 = float(np.percentile(s_val, self.lower_pct))
        self.tau2 = float(np.percentile(s_val, self.upper_pct))
        return self

    # ---------------- inference ----------------
    def predict(self, X) -> np.ndarray:
        """Raw predicted MRR@10, y_hat(q)."""
        return self.pipeline.predict(np.asarray(X, float))

    def normalise(self, y_hat) -> np.ndarray:
        """Equation (3)."""
        span = max(self.y_max - self.y_min, 1e-12)
        return np.clip((np.asarray(y_hat, float) - self.y_min) / span, 0.0, 1.0)

    def score(self, X) -> np.ndarray:
        return self.normalise(self.predict(X))

    def regime(self, s: float) -> str:
        if s < self.tau1:
            return "low"
        if s < self.tau2:
            return "mid"
        return "high"

    def decide(self, s: float, entities=(), ablate: str | None = None, baseline_depth: int = 20) -> Decision:
        """Equations (6)-(8). ``ablate`` removes one head: 'k', 'g' or 'lambda'."""
        regime = self.regime(float(s))
        entities = list(entities)
        k = self.depth[regime]
        g = int(regime == "low" and len(entities) > 0)  # Equation (7)
        weight = self.weight[regime]
        if ablate == "k":
            k = baseline_depth
        elif ablate == "g":
            g = 0
        elif ablate == "lambda":
            weight = None  # the baseline prompt is used
        elif ablate is not None:
            raise ValueError(f"Unknown ablation: {ablate}")
        return Decision(float(s), regime, k, g, weight, entities if g else [])

    # ---------------- persistence ----------------
    def save(self, path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "UnifiedController":
        return joblib.load(path)
