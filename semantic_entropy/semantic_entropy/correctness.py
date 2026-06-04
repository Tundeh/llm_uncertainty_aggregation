"""Check whether a generated answer matches gold QA labels (for PRR evaluation)."""

from __future__ import annotations

import re
import string


def normalize_answer(text: str) -> str:
    """TriviaQA-style normalization."""
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    # Remove punctuation
    exclude = set(string.punctuation)
    text = "".join(ch for ch in text if ch not in exclude)
    return text.strip()


def answer_matches_gold(
    prediction: str,
    gold_answers: list[str],
) -> bool:
    """
    True if prediction contains any normalized gold answer (TriviaQA heuristic).
    """
    if not gold_answers:
        return False

    pred_norm = normalize_answer(prediction)
    for gold in gold_answers:
        g = normalize_answer(gold)
        if not g:
            continue
        if g in pred_norm or pred_norm in g:
            return True
    return False


def pick_majority_answer(answers: list[str]) -> str:
    """Most frequent answer string (tie → first)."""
    if not answers:
        return ""
    from collections import Counter

    return Counter(answers).most_common(1)[0][0]
