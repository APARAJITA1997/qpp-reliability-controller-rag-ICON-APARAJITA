"""Hybrid first-stage retrieval with cross-encoder reranking (Section 3.4).

BM25 and dense retrieval (msmarco-distilbert-base-v4) each propose
``first_stage_depth`` passages; their union is reranked by the
ms-marco-MiniLM-L-6-v2 cross-encoder, whose score is s_r in Equation (1),
and the top ``num_candidates`` (N = 50) are kept.

For large collections (MS MARCO, NQ), first-stage results can be supplied
as TREC run files instead of being computed in memory, for example from a
Pyserini BM25 index and a FAISS dense index.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from .text import tokenize


def load_trec_run(path: str | Path, depth: int | None = None) -> dict[str, list[str]]:
    """Read a TREC run file (qid Q0 docid rank score tag) into ranked lists."""
    scored: dict[str, list[tuple[float, str]]] = defaultdict(list)
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 5:
                scored[parts[0]].append((float(parts[4]), parts[2]))
    run = {}
    for qid, items in scored.items():
        items.sort(key=lambda x: -x[0])
        run[qid] = [pid for _, pid in items[:depth]]
    return run


class HybridRetriever:
    def __init__(self, corpus: dict[str, str], cfg: dict, bm25_run=None, dense_run=None, device=None):
        self.corpus = corpus
        self.pids = list(corpus)
        self.depth = int(cfg.get("first_stage_depth", 100))
        self.num_candidates = int(cfg.get("num_candidates", 50))
        self.batch_size = int(cfg.get("batch_size", 64))
        self.bm25_run = bm25_run
        self.dense_run = dense_run

        from sentence_transformers import CrossEncoder

        self.reranker = CrossEncoder(cfg["reranker"], device=device)

        self._bm25 = None
        if bm25_run is None:
            from rank_bm25 import BM25Okapi

            self._bm25 = BM25Okapi([tokenize(self.corpus[p]) for p in self.pids])

        self._dense_model = None
        self._doc_emb = None
        if dense_run is None:
            from sentence_transformers import SentenceTransformer

            self._dense_model = SentenceTransformer(cfg["dense_model"], device=device)
            self._doc_emb = self._dense_model.encode(
                [self.corpus[p] for p in self.pids],
                batch_size=self.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=True,
            )

    def _bm25_top(self, qid: str, query: str) -> list[str]:
        if self.bm25_run is not None:
            return self.bm25_run.get(qid, [])[: self.depth]
        scores = self._bm25.get_scores(tokenize(query))
        idx = np.argsort(-scores)[: self.depth]
        return [self.pids[i] for i in idx]

    def _dense_top(self, qid: str, query: str) -> list[str]:
        if self.dense_run is not None:
            return self.dense_run.get(qid, [])[: self.depth]
        q = self._dense_model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
        scores = self._doc_emb @ q
        idx = np.argsort(-scores)[: self.depth]
        return [self.pids[i] for i in idx]

    def retrieve(self, qid: str, query: str) -> tuple[list[str], list[float]]:
        """Return the top-N passage ids and their reranker scores s_r(q, p)."""
        pool = list(dict.fromkeys(self._bm25_top(qid, query) + self._dense_top(qid, query)))
        pool = [p for p in pool if p in self.corpus]
        if not pool:
            return [], []
        scores = self.reranker.predict(
            [(query, self.corpus[p]) for p in pool], batch_size=self.batch_size, show_progress_bar=False
        )
        order = np.argsort(-np.asarray(scores))[: self.num_candidates]
        return [pool[i] for i in order], [float(scores[i]) for i in order]
