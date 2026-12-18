"""Stage 5: run Baseline RAG, KG-RAG or QPP-KG-RAG on a split (writes a run .jsonl)."""

import argparse
import pickle

import pandas as pd
from tqdm import tqdm

from qpp_rag.config import load_config
from qpp_rag.controller import UnifiedController
from qpp_rag.data import load_corpus, load_queries, load_split, read_jsonl, write_jsonl
from qpp_rag.embeddings import make_embedder
from qpp_rag.features import FEATURE_NAMES
from qpp_rag.generation import Generator
from qpp_rag.kg import KGExpander, SpacyExtractor
from qpp_rag.pipeline import SYSTEMS, run_query


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--system", choices=SYSTEMS, required=True)
    ap.add_argument("--features", help="features.csv (QPP-KG-RAG)")
    ap.add_argument("--controller", help="controller.joblib (QPP-KG-RAG)")
    ap.add_argument("--graph", help="graph.pkl (KG-RAG, QPP-KG-RAG)")
    ap.add_argument("--ablate", choices=["k", "g", "lambda"], help="remove one decision head (RQ3)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--no-generate", action="store_true", help="retrieval only, no answers")
    ap.add_argument("--claim-task", action="store_true", help="ask for a SciFact verdict")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    corpus, queries = load_corpus(args.data_dir), load_queries(args.data_dir)
    test_ids = set(load_split(args.data_dir, args.split))
    candidates = [c for c in read_jsonl(args.candidates) if c["qid"] in test_ids]
    embedder = make_embedder(cfg["features"]["embed_model"])

    expander = None
    if args.system != "baseline":
        with open(args.graph, "rb") as fh:
            graph = pickle.load(fh)
        expander = KGExpander(graph, SpacyExtractor(cfg["kg"]["spacy_model"]), cfg["kg"]["max_neighbours"])

    controller, features = None, None
    if args.system == "qpp_kg_rag":
        controller = UnifiedController.load(args.controller)
        features = pd.read_csv(args.features, dtype={"qid": str}).set_index("qid")[FEATURE_NAMES]

    generator = None if args.no_generate else Generator(cfg["generation"]["model"], cfg["generation"]["max_new_tokens"])

    rows = []
    for c in tqdm(candidates):
        qid = c["qid"]
        rec = run_query(
            args.system,
            queries[qid],
            c["pids"],
            corpus,
            cfg=cfg,
            embedder=embedder,
            expander=expander,
            controller=controller,
            features=None if features is None else features.loc[qid].to_numpy(),
            ablate=args.ablate,
            generator=generator,
            claim_task=args.claim_task,
        )
        rows.append({"qid": qid, **rec})
    write_jsonl(args.out, rows)


if __name__ == "__main__":
    main()
