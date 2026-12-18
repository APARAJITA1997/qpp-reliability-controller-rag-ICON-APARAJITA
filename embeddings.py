"""Sentence embeddings with unit-length normalisation."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

Embedder = Callable[[Sequence[str]], np.ndarray]


def make_embedder(model_name: str, batch_size: int = 64, device: str | None = None) -> Embedder:
    """Return a function mapping texts to L2-normalised embeddings."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device)

    def embed(texts: Sequence[str]) -> np.ndarray:
        return model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    return embed
