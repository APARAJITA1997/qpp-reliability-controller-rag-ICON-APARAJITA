"""Per-query inference for the three systems compared in the paper (Algorithm 1).

* ``baseline``   Baseline RAG: fixed k = 20, no adaptation.
* ``kg_rag``     KG-RAG: Equation (9) applied to every query with a matched entity.
* ``qpp_kg_rag`` QPP-KG-RAG: the unified controller sets k(q), g(q) and lambda(q).
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from .controller import UnifiedController
from .embeddings import Embedder
from .generation import build_messages, regime_for_weight
from .kg import KGExpander, fused_scores

SYSTEMS = ("baseline", "kg_rag", "qpp_kg_rag")


def _rerank_with_expansion(query, cand_pids, passages, expander, embedder, alpha, entities):
    q_exp, added = expander.expand(query, entities)
    emb = embedder([query, q_exp] + [passages[p] for p in cand_pids])
    scores = fused_scores(emb[0], emb[1], emb[2:], alpha)
    order = np.argsort(-scores, kind="stable")
    return [cand_pids[i] for i in order], q_exp, added


def run_query(
    system: str,
    query: str,
    cand_pids: Sequence[str],
    passages: dict[str, str],
    *,
    cfg: dict,
    embedder: Embedder,
    expander: KGExpander | None = None,
    controller: UnifiedController | None = None,
    features: np.ndarray | None = None,
    ablate: str | None = None,
    generator: Callable[[list[dict]], str] | None = None,
    claim_task: bool = False,
) -> dict:
    """Return the final ranking, the decisions taken, and (optionally) the answer."""
    if system not in SYSTEMS:
        raise ValueError(f"Unknown system: {system}")
    alpha = float(cfg["kg"]["alpha"])
    base_k = int(cfg.get("baseline_depth", 20))
    ranking = list(cand_pids)
    record: dict = {"system": system, "ablate": ablate, "expanded": False, "q_exp": None, "added_terms": []}

    if system == "baseline":
        k, weight, entities, g = base_k, None, [], 0
        record.update(regime=None, score=None)
    elif system == "kg_rag":
        entities = expander.match(query)
        k, weight, g = base_k, None, int(bool(entities))
        record.update(regime=None, score=None)
    else:
        s = float(controller.score(np.asarray(features, float).reshape(1, -1))[0])
        entities = expander.match(query) if expander is not None else []
        decision = controller.decide(s, entities, ablate=ablate, baseline_depth=base_k)
        k, weight, g, entities = decision.k, decision.weight, decision.g, decision.entities
        record.update(regime=decision.regime, score=s)

    if g:
        ranking, q_exp, added = _rerank_with_expansion(query, ranking, passages, expander, embedder, alpha, entities)
        record.update(expanded=True, q_exp=q_exp, added_terms=added)

    context = ranking[:k]
    prompt_regime = regime_for_weight(weight, controller.weight if controller else {})
    record.update(k=k, g=g, weight=weight, prompt=prompt_regime, entities=entities, ranking=ranking, context=context)

    if generator is not None:
        messages = build_messages(query, [passages[p] for p in context], prompt_regime, claim_task)
        record["answer"] = generator(messages)
    return record
