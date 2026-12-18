"""Faithfulness measures (Section 3.7, Equations 11-13)."""

from __future__ import annotations

import re
from typing import Sequence

from ..text import split_sentences

VERDICTS = ("SUPPORTS", "REFUTES", "NOT ENOUGH INFO")


class NLIFaithfulness:
    """FaithNLI: the proportion of answer sentences entailed by the evidence.

    The NLI cross-encoder has a 512-token limit, so each sentence is tested
    against every evidence passage, and it counts as entailed when at least
    one passage entails it.
    """

    def __init__(self, model_name: str = "cross-encoder/nli-deberta-v3-large", batch_size: int = 32, device=None):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device=device)
        self.batch_size = batch_size
        labels = {i: l.lower() for i, l in self.model.model.config.id2label.items()}
        self.entail_idx = next(i for i, l in labels.items() if l.startswith("entail"))

    def __call__(self, answer: str, evidence: Sequence[str]) -> float:
        sentences = split_sentences(answer)
        if not sentences or not evidence:
            return 0.0
        pairs = [(p, s) for s in sentences for p in evidence]
        logits = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        pred = logits.argmax(axis=1).reshape(len(sentences), len(evidence))
        return float((pred == self.entail_idx).any(axis=1).mean())


JUDGE_PROMPT = """You are evaluating whether an answer is faithful to the evidence it was given.

Evidence:
{evidence}

Answer:
{answer}

Rate how well the answer is supported by the evidence on this scale:
5 = every statement is supported by the evidence
4 = almost all statements are supported; minor unsupported details
3 = most statements are supported, but some are not
2 = several important statements are unsupported
1 = the answer is largely unsupported
0 = the answer contradicts the evidence or is unrelated to it

Reply with a single integer from 0 to 5."""


class LLMJudge:
    """FaithLLM: a 0-5 score from Mistral-7B-Instruct-v0.3 (Equation 12)."""

    def __init__(self, generator):
        self.generator = generator  # any callable taking chat messages, e.g. generation.Generator

    def __call__(self, answer: str, evidence: Sequence[str]) -> float:
        text = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(evidence, 1))
        reply = self.generator([{"role": "user", "content": JUDGE_PROMPT.format(evidence=text, answer=answer)}])
        match = re.search(r"\b([0-5])\b", reply)
        return float(match.group(1)) if match else float("nan")


def extract_verdict(answer: str) -> str | None:
    """Read the SciFact verdict from a generated answer."""
    text = answer.upper()
    match = re.search(r"VERDICT\s*:\s*(SUPPORTS|REFUTES|NOT ENOUGH INFO)", text)
    if match:
        return match.group(1)
    for label, pattern in (("NOT ENOUGH INFO", r"NOT ENOUGH"), ("REFUTES", r"REFUTE"), ("SUPPORTS", r"SUPPORT")):
        if re.search(pattern, text):
            return label
    return None


def claim_correct(answer: str, gold: str) -> float:
    """Indicator used in Equation (13)."""
    return float(extract_verdict(answer) == gold.upper())
