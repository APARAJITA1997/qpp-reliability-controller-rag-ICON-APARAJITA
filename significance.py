"""Stage 7: significance tests between systems and the tertile analysis.

Example
-------
python scripts/significance.py \
    --systems baseline=outputs/nq/eval_baseline.csv kg_rag=outputs/nq/eval_kg_rag.csv \
              qpp_kg_rag=outputs/nq/eval_qpp_kg_rag.csv \
    --tertile-system qpp_kg_rag --out outputs/nq/significance.json
"""

import argparse
import itertools
import json

import pandas as pd

from qpp_rag.evaluation.stats import holm, mcnemar, paired_wilcoxon, tertile_analysis

PAIRED = ["mrr10", "ndcg10", "recall10", "rougeL", "faith_nli", "faith_llm"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", required=True, help="name=path/to/eval.csv")
    ap.add_argument("--tertile-system", help="system whose test queries are grouped into tertiles")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    frames = {}
    for item in args.systems:
        name, path = item.split("=", 1)
        frames[name] = pd.read_csv(path, dtype={"qid": str}).set_index("qid").sort_index()
    names = list(frames)
    common = sorted(set.intersection(*(set(f.index) for f in frames.values())))
    frames = {n: f.loc[common] for n, f in frames.items()}

    result = {"n_queries": len(common), "comparisons": {}}
    for metric in PAIRED + ["claim_correct"]:
        if not all(metric in f and f[metric].notna().all() for f in frames.values()):
            continue
        pairs = list(itertools.combinations(names, 2))
        test = mcnemar if metric == "claim_correct" else paired_wilcoxon
        raw = [test(frames[a][metric], frames[b][metric]) for a, b in pairs]
        # Holm correction per dataset and metric, over the system comparisons
        result["comparisons"][metric] = {
            f"{a} vs {b}": {"p_raw": p, "p_holm": q} for (a, b), p, q in zip(pairs, raw, holm(raw))
        }

    if args.tertile_system:
        f = frames[args.tertile_system]
        result["tertiles"] = {m: tertile_analysis(f["score"], f[m]) for m in ("faith_nli", "faith_llm") if m in f}

    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
