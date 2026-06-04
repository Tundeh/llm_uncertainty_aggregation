"""
Semantic Entropy per proposal Eq. (1)-(2).

  SE(x) = - sum_c p(c|x) log p(c|x)

Monte Carlo estimate with N sampled generations s^(i):

  p_hat(c|x) = (1/N) sum_i 1[s^(i) in cluster c]
  SE(x) approx - sum_{c in C} p_hat(c|x) log p_hat(c|x)
"""

from __future__ import annotations

import math
from collections import Counter


def estimate_cluster_probabilities(
    cluster_labels: list[int],
    num_generations: int | None = None,
) -> dict[int, float]:
    """
    p_hat(c|x) = (1/N) * |{i : s^(i) = c}|  (proposal Eq. 2)
    """
    n = num_generations if num_generations is not None else len(cluster_labels)
    if n == 0:
        return {}

    counts = Counter(cluster_labels)
    return {cluster_id: count / n for cluster_id, count in counts.items()}


def compute_semantic_entropy(
    cluster_labels: list[int],
    num_generations: int | None = None,
    log_base: str = "natural",
) -> float:
    """
    Compute s_sem(x) via Monte Carlo cluster frequencies (proposal Eq. 2).

    Args:
        cluster_labels: cluster id for each sampled generation s^(i)
        num_generations: N in the proposal; defaults to len(cluster_labels)
        log_base: "natural" (nats, default) or "2" (bits)
    """
    if not cluster_labels:
        return 0.0

    probs = estimate_cluster_probabilities(cluster_labels, num_generations)
    log_fn = math.log if log_base == "natural" else math.log2

    entropy = 0.0
    for p in probs.values():
        if p > 0:
            entropy -= p * log_fn(p)

    return entropy


def normalized_semantic_entropy(
    cluster_labels: list[int],
    num_generations: int | None = None,
) -> float:
    """
    H / log(K) where K = number of non-empty clusters.
    Returns 0 if K <= 1. Useful for comparing across different N.
    """
    if not cluster_labels:
        return 0.0

    k = len(set(cluster_labels))
    if k <= 1:
        return 0.0

    h = compute_semantic_entropy(cluster_labels, num_generations)
    max_h = math.log(k) if k > 1 else 1.0
    return h / max_h if max_h > 0 else 0.0


def cluster_counts(labels: list[int]) -> dict[str, int]:
    """JSON-friendly cluster sizes."""
    counts = Counter(labels)
    return {str(k): v for k, v in sorted(counts.items())}


# Backward-compatible alias
compute_entropy = compute_semantic_entropy
