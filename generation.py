"""Prompt-level generation conditioning (Section 3.6, Equation 10)."""

from __future__ import annotations

from typing import Sequence

SYSTEM = "You are a careful assistant that answers questions using retrieved evidence."

INSTRUCTIONS = {
    # lambda(q) = 0.25: retrieval predicted to be poor
    "low": (
        "The retrieved passages below may be incomplete or only partly relevant. Treat them with caution: "
        "use a passage only where it clearly addresses the question, and otherwise rely on your own knowledge. "
        "Do not state anything that a passage contradicts."
    ),
    # lambda(q) = 0.55
    "mid": (
        "Answer using the retrieved passages below together with your own knowledge. Prefer the passages where "
        "they are relevant, and use your own knowledge to fill gaps."
    ),
    # lambda(q) = 0.80: retrieval predicted to be good
    "high": (
        "Answer using the retrieved passages below as the primary source. Base every statement on the passages, "
        "and do not add information that they do not support."
    ),
    # Baseline RAG, KG-RAG, and the controller without lambda(q)
    "baseline": "Answer the question using the retrieved passages below.",
}

SCIFACT_SUFFIX = (
    " Then give a verdict on the claim on a final line in the form 'Verdict: SUPPORTS', "
    "'Verdict: REFUTES' or 'Verdict: NOT ENOUGH INFO'."
)


def regime_for_weight(weight: float | None, weights: dict[str, float]) -> str:
    if weight is None:
        return "baseline"
    for regime, value in weights.items():
        if abs(value - weight) < 1e-9:
            return regime
    raise ValueError(f"No prompt regime for lambda = {weight}")


def build_messages(question: str, passages: Sequence[str], regime: str, claim_task: bool = False) -> list[dict]:
    instruction = INSTRUCTIONS[regime] + (SCIFACT_SUFFIX if claim_task else "")
    context = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, 1))
    label = "Claim" if claim_task else "Question"
    user = f"{instruction}\n\nPassages:\n{context}\n\n{label}: {question}\nAnswer:"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


class Generator:
    """Greedy decoding with a Hugging Face chat model (Qwen2.5-7B-Instruct)."""

    def __init__(self, model_name: str, max_new_tokens: int = 256, max_input_tokens: int = 30000):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map="auto")
        self.max_new_tokens = max_new_tokens
        self.max_input_tokens = max_input_tokens

    def __call__(self, messages: list[dict]) -> str:
        import torch

        ids = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
        ids = ids[:, -self.max_input_tokens :].to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(out[0, ids.shape[1] :], skip_special_tokens=True).strip()
