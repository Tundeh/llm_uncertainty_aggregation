"""Load QA benchmarks named in the proposal (TriviaQA, CoQA) or local JSON."""

from __future__ import annotations

import json
from pathlib import Path


def load_questions_json(path: str | Path) -> list[dict]:
    """
    Local JSON format:
    [
      {
        "question_id": "q1",
        "question": "...",
        "gold_answers": ["Paris", "paris"],
        "context": "optional for CoQA-style"
      }
    ]
    """
    with Path(path).open(encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "questions" in data:
        data = data["questions"]
    return data


def load_triviaqa(
    split: str = "validation",
    max_samples: int | None = 100,
    subset: str = "rc.nocontext",
) -> list[dict]:
    """HuggingFace TriviaQA (proposal benchmark)."""
    from datasets import load_dataset

    dataset_id = "mandarjoshi/trivia_qa"
    try:
        ds = load_dataset(dataset_id, subset, split=split, streaming=True)
        rows = []
        for i, row in enumerate(ds):
            rows.append(row)
            if max_samples and i + 1 >= max_samples:
                break
    except Exception:
        ds = load_dataset(dataset_id, subset, split=split)
        n = min(max_samples, len(ds)) if max_samples else len(ds)
        rows = [ds[i] for i in range(n)]

    items = []
    for i, row in enumerate(rows):
        answer_data = row.get("answer", {})
        aliases = answer_data.get("aliases", [])
        value = answer_data.get("value", "")
        gold = list({value, *aliases}) if value else list(aliases)

        items.append(
            {
                "question_id": f"triviaqa_{split}_{i}",
                "question": row["question"],
                "gold_answers": [g for g in gold if g],
                "benchmark": "triviaqa",
            }
        )
    return items


def load_coqa(
    split: str = "validation",
    max_samples: int | None = 100,
) -> list[dict]:
    """HuggingFace CoQA (proposal benchmark). Falls back across known dataset IDs."""
    from datasets import load_dataset

    last_error = None
    for dataset_id in ("coqa", "stanfordnlp/coqa"):
        try:
            ds = load_dataset(dataset_id, split=split, trust_remote_code=True)
            break
        except Exception as e:
            last_error = e
            ds = None
    else:
        raise RuntimeError(
            f"Could not load CoQA from HuggingFace ({last_error}). "
            "Export questions to data/questions.json and use --benchmark json."
        ) from last_error

    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))

    items = []
    for i, row in enumerate(ds):
        story = row.get("story", row.get("source", ""))
        questions = row.get("questions", [])
        q = questions[0] if questions else row.get("question", "")

        gold = []
        answers = row.get("answers", {})
        if isinstance(answers, dict):
            texts = answers.get("input_text", answers.get("text", []))
            if texts:
                gold = list(texts) if isinstance(texts, list) else [texts]

        items.append(
            {
                "question_id": f"coqa_{split}_{i}",
                "question": q,
                "context": story,
                "gold_answers": [g for g in gold if g],
                "benchmark": "coqa",
            }
        )
    return items


def load_benchmark(
    name: str,
    path: str | Path | None = None,
    max_samples: int | None = 100,
) -> list[dict]:
    name = name.lower()
    if name == "json":
        if not path:
            raise ValueError("path required for benchmark=json")
        return load_questions_json(path)
    if name == "triviaqa":
        return load_triviaqa(max_samples=max_samples)
    if name == "coqa":
        return load_coqa(max_samples=max_samples)
    raise ValueError(f"Unknown benchmark: {name}. Use triviaqa, coqa, or json.")
