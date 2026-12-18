"""Stage 2: the 13 QPP features and the MRR@10 target (writes features.csv)."""

import argparse

import pandas as pd
from tqdm import tqdm

from qpp_rag.config import load_config
from qpp_rag.data import load_corpus, load_qrels, load_queries, read_jsonl
from qpp_rag.embeddings import make_embedder
from qpp_rag.evaluation.metrics import mrr_at_k
from qpp_rag.features import FEATURE_NAMES, CorpusStats, FeatureExtractor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    fcfg = cfg["features"]
    corpus, queries = load_corpus(args.data_dir), load_queries(args.data_dir)
    qrels = load_qrels(args.data_dir, "all")
    stats = CorpusStats.from_texts(corpus.values(), max_docs=fcfg.get("stats_max_docs"), seed=cfg["seed"])
    extractor = FeatureExtractor(
        make_embedder(fcfg["embed_model"]),
        stats,
        pool_size=fcfg["pool_size"],
        high_sim_threshold=fcfg["high_sim_threshold"],
    )

    rows = []
    for c in tqdm(list(read_jsonl(args.candidates))):
        qid = c["qid"]
        feats = extractor.extract(queries[qid], [corpus[p] for p in c["pids"]], c["scores"])
        # Target: MRR@10 of the reranked candidate list. Relevance judgements
        # are used only here, never as features (Section 4.3).
        rows.append({"qid": qid, "split": c["split"], **feats, "mrr10": mrr_at_k(c["pids"], qrels.get(qid, {}), 10)})
    pd.DataFrame(rows, columns=["qid", "split", *FEATURE_NAMES, "mrr10"]).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
