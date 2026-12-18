"""Retrieval metrics and ROUGE-L."""

from __future__ import annotations

import math
from typing import Sequence


def mrr_at_k(ranking: Sequence[str], qrels: dict[str, int], k: int = 10) -> float:
    for i, pid in enumerate(ranking[:k], 1):
        if qrels.get(pid, 0) > 0:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranking: Sequence[str], qrels: dict[str, int], k: int = 10) -> float:
    dcg = sum((2 ** qrels.get(pid, 0) - 1) / math.log2(i + 1) for i, pid in enumerate(ranking[:k], 1))
    ideal = sorted((r for r in qrels.values() if r > 0), reverse=True)[:k]
    idcg = sum((2**r - 1) / math.log2(i + 1) for i, r in enumerate(ideal, 1))
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(ranking: Sequence[str], qrels: dict[str, int], k: int = 10) -> float:
    relevant = {p for p, r in qrels.items() if r > 0}
    if not relevant:
        return 0.0
    return len(relevant & set(ranking[:k])) / len(relevant)


_rouge = None


def rouge_l(prediction: str, references: Sequence[str]) -> float:
    """ROUGE-L F-measure, maximised over the reference answers."""
    global _rouge
    if not references:
        return float("nan")
    if _rouge is None:
        from rouge_score import rouge_scorer

        _rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return max(_rouge.score(ref, prediction)["rougeL"].fmeasure for ref in references)
