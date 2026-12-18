"""Stage 1: hybrid retrieval and reranking (writes candidates.jsonl)."""

import argparse

from tqdm import tqdm

from qpp_rag.config import load_config
from qpp_rag.data import load_corpus, load_queries, load_split, write_jsonl
from qpp_rag.retrieval import HybridRetriever, load_trec_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--bm25-run", help="optional TREC run file for BM25 (large collections)")
    ap.add_argument("--dense-run", help="optional TREC run file for dense retrieval (large collections)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    corpus, queries = load_corpus(args.data_dir), load_queries(args.data_dir)
    depth = cfg["retrieval"]["first_stage_depth"]
    retriever = HybridRetriever(
        corpus,
        cfg["retrieval"],
        bm25_run=load_trec_run(args.bm25_run, depth) if args.bm25_run else None,
        dense_run=load_trec_run(args.dense_run, depth) if args.dense_run else None,
    )
    rows = []
    for split in args.splits:
        for qid in tqdm(load_split(args.data_dir, split), desc=split):
            pids, scores = retriever.retrieve(qid, queries[qid])
            rows.append({"qid": qid, "split": split, "pids": pids, "scores": scores})
    write_jsonl(args.out, rows)


if __name__ == "__main__":
    main()
