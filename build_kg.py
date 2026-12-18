"""Stage 4: build the co-occurrence knowledge graph (writes graph.pkl)."""

import argparse
import pickle

from tqdm import tqdm

from qpp_rag.config import load_config
from qpp_rag.data import load_corpus
from qpp_rag.kg import SpacyExtractor, build_cooccurrence_graph


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-process", type=int, default=1)
    args = ap.parse_args()

    cfg = load_config(args.config)["kg"]
    texts = list(load_corpus(args.data_dir).values())
    if cfg.get("max_docs"):
        texts = texts[: cfg["max_docs"]]
    extractor = SpacyExtractor(cfg["spacy_model"], n_process=args.n_process)
    graph = build_cooccurrence_graph(tqdm(texts), extractor, window=cfg["window"], min_count=cfg["min_edge_count"])
    print(f"nodes: {graph.number_of_nodes():,}  edges: {graph.number_of_edges():,}")
    with open(args.out, "wb") as fh:
        pickle.dump(graph, fh)


if __name__ == "__main__":
    main()
