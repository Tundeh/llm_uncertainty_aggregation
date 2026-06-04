"""Embed answers and cluster them by semantic similarity."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sentence_transformers import SentenceTransformer


def load_embedding_model(model_name: str, device: str | None = None) -> SentenceTransformer:
    """Load a sentence-transformers model (cached after first download)."""
    return SentenceTransformer(model_name, device=device)


def embed_answers(
    answers: list[str],
    model: SentenceTransformer,
    batch_size: int = 32,
) -> np.ndarray:
    """Convert each answer string into a dense vector."""
    return model.encode(
        answers,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )


def cluster_embeddings(
    embeddings: np.ndarray,
    distance_threshold: float = 0.25,
) -> list[int]:
    """
    Group similar embeddings into clusters using cosine distance.

    distance_threshold controls how strict merging is:
      - lower  -> more clusters (stricter, answers must be very similar)
      - higher -> fewer clusters (looser, more answers grouped together)

    sklearn uses cosine *distance* (0 = identical, 2 = opposite for unit vectors).
    """
    if len(embeddings) == 0:
        return []

    if len(embeddings) == 1:
        return [0]

    clustering = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=distance_threshold,
        metric="cosine",
        linkage="average",
    )
    labels = clustering.fit_predict(embeddings)
    return labels.tolist()
