"""Cache sampled generations to avoid re-running the LLM when tuning clustering."""

from __future__ import annotations

import json
from pathlib import Path


def cache_path(cache_dir: Path, question_id: str) -> Path:
    safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(question_id))
    return cache_dir / f"{safe_id}.json"


def load_cached_answers(cache_dir: Path, question_id: str) -> list[str] | None:
    path = cache_path(cache_dir, question_id)
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    return data.get("answers")


def save_cached_answers(
    cache_dir: Path,
    question_id: str,
    question: str,
    answers: list[str],
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_path(cache_dir, question_id)
    with path.open("w", encoding="utf-8") as f:
        json.dump(
            {"question_id": question_id, "question": question, "answers": answers},
            f,
            indent=2,
            ensure_ascii=False,
        )
