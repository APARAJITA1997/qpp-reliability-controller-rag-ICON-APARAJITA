"""Stage 3: model selection, training, thresholds and RQ1 predictive validity."""

import argparse
import json
from pathlib import Path

import pandas as pd

from qpp_rag.config import load_config
from qpp_rag.controller import UnifiedController
from qpp_rag.evaluation.stats import predictive_validity
from qpp_rag.features import FEATURE_NAMES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", help="skip model selection and use this regressor")
    args = ap.parse_args()

    cfg = load_config(args.config)
    df = pd.read_csv(args.features, dtype={"qid": str})
    parts = {s: df[df.split == s] for s in ("train", "val", "test")}
    X = {s: p[FEATURE_NAMES].to_numpy() for s, p in parts.items()}
    y = {s: p["mrr10"].to_numpy() for s, p in parts.items()}

    ctrl = UnifiedController(cfg["controller"])
    report = {}
    if args.model is None:
        report["cross_validation"] = ctrl.cross_validate(X["train"], y["train"])
        model = max(report["cross_validation"], key=lambda n: report["cross_validation"][n]["pearson_mean"])
    else:
        model = args.model
    ctrl.fit(X["train"], y["train"], X["val"], model_name=model, seed=cfg["seed"])

    report.update(
        selected_model=ctrl.model_name,
        y_hat_min=ctrl.y_min,
        y_hat_max=ctrl.y_max,
        tau1=ctrl.tau1,
        tau2=ctrl.tau2,
        test=predictive_validity(ctrl.predict(X["test"]), y["test"], cfg["controller"].get("kappa_weights", "linear")),
    )
    s_test = ctrl.score(X["test"])
    report["test_regime_share"] = {r: float(sum(ctrl.regime(s) == r for s in s_test) / len(s_test)) for r in ("low", "mid", "high")}

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ctrl.save(out / "controller.joblib")
    (out / "controller_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "cross_validation"}, indent=2))


if __name__ == "__main__":
    main()
