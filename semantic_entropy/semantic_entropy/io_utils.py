"""Save semantic entropy results to JSON or CSV."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def save_json(results: list[dict] | dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def save_csv(results: list[dict], path: str | Path) -> None:
    """Full per-question results."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for r in results:
        rows.append(
            {
                "question_id": r.get("question_id"),
                "question": r.get("question"),
                "s_sem": r.get("s_sem", r.get("semantic_entropy")),
                "semantic_entropy": r.get("semantic_entropy"),
                "s_sem_normalized": r.get("s_sem_normalized"),
                "num_clusters": r.get("num_clusters", len(r.get("cluster_counts", {}))),
                "num_generations": r.get("num_generations"),
                "clustering_method": r.get("clustering_method"),
                "is_correct": r.get("is_correct"),
                "answers": " | ".join(r.get("answers", [])),
                "cluster_labels": str(r.get("cluster_labels", [])),
            }
        )

    pd.DataFrame(rows).to_csv(path, index=False)


def save_signals_csv(results: list[dict], path: str | Path) -> None:
    """
    Minimal export for latent aggregation (proposal Eq. 10).

    Teammates merge on question_id with s_risk, s_var later.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for r in results:
        rows.append(
            {
                "question_id": r.get("question_id"),
                "s_sem": r.get("s_sem", r.get("semantic_entropy")),
                "num_generations": r.get("num_generations"),
                "num_clusters": r.get("num_clusters"),
                "clustering_method": r.get("clustering_method"),
                "is_correct": r.get("is_correct"),
                "benchmark": r.get("benchmark"),
            }
        )

    pd.DataFrame(rows).to_csv(path, index=False)
