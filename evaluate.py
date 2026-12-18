"""Stage 6: per-query retrieval, overlap and faithfulness scores for one run."""

import argparse

import numpy as np
import pandas as pd
from tqdm import tqdm

from qpp_rag.config import load_config
from qpp_rag.data import load_answers, load_corpus, load_qrels, load_verdicts, read_jsonl
from qpp_rag.evaluation.faithfulness import LLMJudge, NLIFaithfulness, claim_correct
from qpp_rag.evaluation.metrics import mrr_at_k, ndcg_at_k, recall_at_k, rouge_l
from qpp_rag.evaluation.stats import mean_ci
from qpp_rag.generation import Generator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--no-faithfulness", action="store_true")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    corpus = load_corpus(args.data_dir)
    qrels = load_qrels(args.data_dir, "all")
    answers, verdicts = load_answers(args.data_dir), load_verdicts(args.data_dir)
    run = list(read_jsonl(args.run))

    nli = judge = None
    if not args.no_faithfulness:
        nli = NLIFaithfulness(cfg["evaluation"]["nli_model"])
        if not args.no_judge:
            judge = LLMJudge(Generator(cfg["evaluation"]["judge_model"], max_new_tokens=8))

    rows = []
    for r in tqdm(run):
        qid, rel = r["qid"], qrels.get(r["qid"], {})
        row = {
            "qid": qid,
            "regime": r.get("regime"),
            "score": r.get("score"),
            "expanded": r.get("expanded"),
            "mrr10": mrr_at_k(r["ranking"], rel, 10),
            "ndcg10": ndcg_at_k(r["ranking"], rel, 10),
            "recall10": recall_at_k(r["ranking"], rel, 10),
        }
        answer = r.get("answer")
        if answer is not None:
            evidence = [corpus[p] for p in r["context"]]
            row["rougeL"] = rouge_l(answer, answers.get(qid, []))
            if nli is not None:
                row["faith_nli"] = nli(answer, evidence)
            if judge is not None:
                row["faith_llm"] = judge(answer, evidence)
            if qid in verdicts:
                row["claim_correct"] = claim_correct(answer, verdicts[qid])
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    for col in df.columns:
        if col in ("qid", "regime", "score", "expanded"):
            continue
        m, lo, hi = mean_ci(df[col].astype(float).to_numpy())
        if not np.isnan(m):
            print(f"{col:>14}: {m:.3f} [{lo:.3f}, {hi:.3f}]")
    if "expanded" in df:
        print(f"{'KG invoked':>14}: {df['expanded'].astype(bool).mean():.1%}")


if __name__ == "__main__":
    main()
