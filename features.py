"""The thirteen-dimensional QPP feature vector x(q) (Section 3.2).

Features are computed from the N0 = 20 top-ranked passages. Similarities
are cosine similarities between all-MiniLM-L6-v2 embeddings. Where the paper
does not fix a formula, the choice made here is stated in the docstring of
the corresponding function and in the README.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from typing import Sequence

import numpy as np

from .embeddings import Embedder
from .text import tokenize

FEATURE_NAMES = [
    "max_sim",
    "sim_variance",
    "high_sim_count",
    "rank_dropoff",
    "emb_variance",
    "term_overlap",
    "query_length",
    "query_idf_sum",
    "query_entropy",
    "clarity",
    "wig",
    "nqc",
    "mean_sim",
]


class CorpusStats:
    """Document and collection frequencies, optionally from a random sample."""

    def __init__(self, doc_freq: Counter, coll_freq: Counter, num_docs: int, num_tokens: int):
        self.doc_freq = doc_freq
        self.coll_freq = coll_freq
        self.num_docs = max(num_docs, 1)
        self.num_tokens = max(num_tokens, 1)
        self.vocab_size = max(len(coll_freq), 1)

    @classmethod
    def from_texts(cls, texts: Sequence[str], max_docs: int | None = None, seed: int = 42) -> "CorpusStats":
        texts = list(texts)
        if max_docs is not None and len(texts) > max_docs:
            texts = random.Random(seed).sample(texts, max_docs)
        df: Counter = Counter()
        cf: Counter = Counter()
        n_tok = 0
        for text in texts:
            toks = tokenize(text)
            n_tok += len(toks)
            cf.update(toks)
            df.update(set(toks))
        return cls(df, cf, len(texts), n_tok)

    def idf(self, term: str) -> float:
        df = self.doc_freq.get(term, 0)
        return math.log((self.num_docs - df + 0.5) / (df + 0.5) + 1.0)

    def coll_prob(self, term: str) -> float:
        """Add-one smoothed collection language model P_C(w)."""
        return (self.coll_freq.get(term, 0) + 1.0) / (self.num_tokens + self.vocab_size)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def clarity_score(query_terms, pool_tokens, weights, stats: CorpusStats, jm_lambda: float = 0.6) -> float:
    """Clarity (Cronen-Townsend et al., 2002).

    P(w|Q) = sum_d P(w|d) P(d|Q), with P(d|Q) from the normalised retrieval
    scores and P(w|d) Jelinek-Mercer smoothed with the collection model.
    Returns KL(P(.|Q) || P_C) over the vocabulary of the pool.
    """
    if not pool_tokens:
        return 0.0
    vocab = set().union(*[set(t) for t in pool_tokens]) | set(query_terms)
    p_wq: dict[str, float] = {w: 0.0 for w in vocab}
    for toks, wd in zip(pool_tokens, weights):
        counts = Counter(toks)
        length = max(len(toks), 1)
        for w in vocab:
            p_wd = jm_lambda * counts.get(w, 0) / length + (1 - jm_lambda) * stats.coll_prob(w)
            p_wq[w] += wd * p_wd
    total = sum(p_wq.values())
    score = 0.0
    for w, p in p_wq.items():
        p /= total
        if p > 0:
            score += p * math.log(p / stats.coll_prob(w))
    return float(score)


class FeatureExtractor:
    def __init__(
        self,
        embedder: Embedder,
        stats: CorpusStats,
        pool_size: int = 20,
        high_sim_threshold: float = 0.5,
        eps: float = 1e-12,
    ):
        self.embed = embedder
        self.stats = stats
        self.pool_size = pool_size
        self.high_sim_threshold = high_sim_threshold
        self.eps = eps

    def extract(self, query: str, passages: Sequence[str], scores: Sequence[float]) -> dict[str, float]:
        """Compute x(q) from the ranked candidates (texts and reranker scores)."""
        n0 = min(self.pool_size, len(passages))
        if n0 == 0:
            return {name: 0.0 for name in FEATURE_NAMES}
        pool = list(passages[:n0])
        emb = self.embed([query] + pool)
        q_emb, p_emb = emb[0], emb[1:]
        sims = p_emb @ q_emb

        probs = _sigmoid(np.asarray(scores, dtype=float))  # reranker logits mapped to (0, 1)
        top = probs[:n0]

        q_terms = tokenize(query)
        q_set = set(q_terms)
        pool_tokens = [tokenize(p) for p in pool]

        overlap = [len(q_set & set(t)) / len(q_set) for t in pool_tokens] if q_set else [0.0]
        term_counts = Counter()
        for toks in pool_tokens:
            term_counts.update(t for t in toks if t in q_set)
        total = sum(term_counts.values())
        entropy = -sum((c / total) * math.log(c / total) for c in term_counts.values()) if total else 0.0

        weights = top / max(top.sum(), self.eps)
        norm = math.sqrt(max(len(q_terms), 1))

        return {
            "max_sim": float(sims.max()),
            "sim_variance": float(sims.var()),
            "high_sim_count": float((sims >= self.high_sim_threshold).sum()),
            "rank_dropoff": float(top[0] - top[-1]),
            "emb_variance": float(p_emb.var(axis=0).mean()),
            "term_overlap": float(np.mean(overlap)),
            "query_length": float(len(q_terms)),
            "query_idf_sum": float(sum(self.stats.idf(t) for t in q_terms)),
            "query_entropy": float(entropy),
            "clarity": clarity_score(q_terms, pool_tokens, weights, self.stats),
            "wig": float((top.mean() - probs.mean()) / norm),
            "nqc": float(top.std() / (abs(probs.mean()) + self.eps)),
            "mean_sim": float(sims.mean()),  # Equation (2)
        }
