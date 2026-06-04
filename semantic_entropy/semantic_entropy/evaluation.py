"""
Evaluation metrics from the proposal (Semantic Entropy signal only).

- Prediction Rejection Ratio (PRR) on QA benchmarks (TriviaQA, CoQA)
- Correlation with failure labels (incorrect predictions)
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def prediction_rejection_ratio(
    uncertainties: Sequence[float],
    is_correct: Sequence[bool],
    n_points: int = 20,
) -> float:
    """
    PRR: mean accuracy gain when rejecting most uncertain vs random rejection.

    Higher uncertainty → reject first. Compares uncertainty-based selective
    prediction to a random rejection baseline (proposal: comparative performance).

    Returns:
        Scalar in roughly [-1, 1]; higher is better uncertainty ranking.
    """
    u = np.asarray(uncertainties, dtype=float)
    y = np.asarray(is_correct, dtype=float)

    if len(u) < 2:
        return 0.0

    n = len(u)
    fracs = np.linspace(0.05, 0.95, n_points)
    gains = []

    for frac in fracs:
        k = int(frac * n)
        if k == 0 or k >= n:
            continue

        # Reject k most uncertain
        uncertain_order = np.argsort(-u)
        reject_idx = uncertain_order[:k]
        keep_mask = np.ones(n, dtype=bool)
        keep_mask[reject_idx] = False

        acc_selective = y[keep_mask].mean() if keep_mask.any() else 0.0

        # Random rejection baseline (average over permutations via sampling)
        rng = np.random.default_rng(42)
        random_accs = []
        for _ in range(30):
            rand_reject = rng.choice(n, size=k, replace=False)
            rm = np.ones(n, dtype=bool)
            rm[rand_reject] = False
            random_accs.append(y[rm].mean() if rm.any() else 0.0)
        acc_random = float(np.mean(random_accs))

        gains.append(acc_selective - acc_random)

    return float(np.mean(gains)) if gains else 0.0


def uncertainty_auroc(
    uncertainties: Sequence[float],
    is_correct: Sequence[bool],
) -> float:
    """
    AUROC: do higher uncertainties predict incorrect answers?
    incorrect = positive class (failure detection).
    """
    try:
        from sklearn.metrics import roc_auc_score
    except ImportError:
        return float("nan")

    y = np.asarray(is_correct, dtype=int)
    u = np.asarray(uncertainties, dtype=float)
    failures = (1 - y).astype(int)

    if failures.sum() == 0 or failures.sum() == len(failures):
        return float("nan")

    return float(roc_auc_score(failures, u))


def spearman_correlation(
    uncertainties: Sequence[float],
    is_correct: Sequence[bool],
) -> float:
    """Rank correlation: uncertainty vs failure (proposal practical utility)."""
    from scipy.stats import spearmanr

    u = np.asarray(uncertainties, dtype=float)
    failures = 1.0 - np.asarray(is_correct, dtype=float)
    corr, _ = spearmanr(u, failures)
    return float(corr) if not math.isnan(corr) else 0.0


def summarize_evaluation(results: list[dict]) -> dict:
    """
    Aggregate metrics from pipeline results that include:
      - s_sem (or semantic_entropy)
      - is_correct (bool)
    """
    valid = [r for r in results if "is_correct" in r and r.get("is_correct") is not None]
    if not valid:
        return {"error": "No results with is_correct labels. Run evaluate script first."}

    uncertainties = [r.get("s_sem", r.get("semantic_entropy", 0.0)) for r in valid]
    is_correct = [bool(r["is_correct"]) for r in valid]

    return {
        "n_questions": len(valid),
        "prr": round(prediction_rejection_ratio(uncertainties, is_correct), 4),
        "auroc_failure_detection": round(uncertainty_auroc(uncertainties, is_correct), 4),
        "spearman_uncertainty_vs_failure": round(
            spearman_correlation(uncertainties, is_correct), 4
        ),
        "mean_s_sem": round(float(np.mean(uncertainties)), 4),
        "mean_s_sem_correct": round(
            float(np.mean([u for u, c in zip(uncertainties, is_correct) if c])), 4
        ),
        "mean_s_sem_incorrect": round(
            float(np.mean([u for u, c in zip(uncertainties, is_correct) if not c])), 4
        ),
    }
