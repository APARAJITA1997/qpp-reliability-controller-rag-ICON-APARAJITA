"""Corpus-derived co-occurrence knowledge graph and query expansion (Section 3.5).

Entities, noun chunks and tokens are extracted with spaCy (en_core_web_sm,
or SciSpacy en_core_sci_sm for SciFact). Nodes co-occurring within a
five-token window are connected, and edges observed at least twice are
kept. When g(q) = 1, each query entity found in the graph is expanded with
up to five neighbours, and the candidates are rescored with Equation (9).
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Sequence

import networkx as nx
import numpy as np

from .text import tokenize

Mention = tuple[str, int]  # (node label, token position)


class SpacyExtractor:
    """Entities, noun chunks and content tokens with their token positions."""

    def __init__(self, model: str = "en_core_web_sm", batch_size: int = 256, n_process: int = 1):
        import spacy

        self.nlp = spacy.load(model)
        self.batch_size = batch_size
        self.n_process = n_process

    @staticmethod
    def _norm(text: str) -> str:
        return " ".join(text.lower().split())

    def _mentions(self, doc) -> list[Mention]:
        out: list[Mention] = []
        for ent in doc.ents:
            out.append((self._norm(ent.text), ent.start))
        if doc.has_annotation("DEP"):
            for chunk in doc.noun_chunks:
                out.append((self._norm(chunk.text), chunk.start))
        for tok in doc:
            if tok.is_alpha and not tok.is_stop and len(tok) > 2:
                out.append((tok.lower_, tok.i))
        return [m for m in out if m[0]]

    def extract(self, text: str) -> list[Mention]:
        return self._mentions(self.nlp(text))

    def extract_many(self, texts: Iterable[str]):
        for doc in self.nlp.pipe(texts, batch_size=self.batch_size, n_process=self.n_process):
            yield self._mentions(doc)


class SimpleExtractor:
    """Dependency-free fallback: lower-cased tokens longer than two characters.

    Used for tests; experiments use :class:`SpacyExtractor`.
    """

    def extract(self, text: str) -> list[Mention]:
        return [(t, i) for i, t in enumerate(tokenize(text)) if len(t) > 2]

    def extract_many(self, texts: Iterable[str]):
        for text in texts:
            yield self.extract(text)


def build_cooccurrence_graph(texts: Iterable[str], extractor, window: int = 5, min_count: int = 2) -> nx.Graph:
    """Connect nodes whose positions lie within ``window`` tokens of each other."""
    counts: Counter = Counter()
    for mentions in extractor.extract_many(texts):
        mentions = sorted(mentions, key=lambda m: m[1])
        for i, (a, pa) in enumerate(mentions):
            for b, pb in mentions[i + 1 :]:
                if pb - pa >= window:
                    break
                if a != b:
                    counts[tuple(sorted((a, b)))] += 1
    graph = nx.Graph()
    for (a, b), c in counts.items():
        if c >= min_count:
            graph.add_edge(a, b, weight=c)
    return graph


class KGExpander:
    def __init__(self, graph: nx.Graph, extractor, max_neighbours: int = 5):
        self.graph = graph
        self.extractor = extractor
        self.max_neighbours = max_neighbours

    def match(self, query: str) -> list[str]:
        """E_G(q): query entities that are nodes of the graph."""
        seen = []
        for node, _ in self.extractor.extract(query):
            if node in self.graph and node not in seen:
                seen.append(node)
        return seen

    def expand(self, query: str, entities: Sequence[str] | None = None) -> tuple[str, list[str]]:
        """Return q_exp and the added neighbour terms."""
        entities = self.match(query) if entities is None else list(entities)
        added: list[str] = []
        q_terms = set(entities)
        for ent in entities:
            nbrs = sorted(self.graph[ent].items(), key=lambda kv: (-kv[1].get("weight", 1), kv[0]))
            picked = [n for n, _ in nbrs if n not in q_terms and n not in added][: self.max_neighbours]
            added.extend(picked)
        q_exp = query if not added else f"{query} {' '.join(added)}"
        return q_exp, added


def fused_scores(q_emb: np.ndarray, qexp_emb: np.ndarray, p_emb: np.ndarray, alpha: float = 0.70) -> np.ndarray:
    """Equation (9): alpha * sim(q, p) + (1 - alpha) * sim(q_exp, p)."""
    return alpha * (p_emb @ q_emb) + (1.0 - alpha) * (p_emb @ qexp_emb)
