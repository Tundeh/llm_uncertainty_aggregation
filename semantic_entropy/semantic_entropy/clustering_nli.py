"""
Semantic clustering via bidirectional entailment (proposal methodology).

Two generations are semantically equivalent iff:
  entail(A, B) AND entail(B, A)

Clusters are equivalence classes (connected components) over mutual entailment.
"""

from __future__ import annotations

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def load_nli_model(
    model_name: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
    device: str | None = None,
):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.to(device)
    model.eval()
    return tokenizer, model, device


def _format_pair(
    text_a: str,
    text_b: str,
    question: str | None = None,
) -> tuple[str, str]:
    """Wrap QA answers with question context when condition_on_question=True."""
    if question:
        premise = f"Question: {question}\nAnswer: {text_a}"
        hypothesis = f"Question: {question}\nAnswer: {text_b}"
        return premise, hypothesis
    return text_a, text_b


def _entailment_prob(
    premise: str,
    hypothesis: str,
    tokenizer,
    model,
    device: str,
) -> float:
    inputs = tokenizer(
        premise,
        hypothesis,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    ).to(device)

    with torch.no_grad():
        logits = model(**inputs).logits[0]
        probs = torch.softmax(logits, dim=-1)

    return probs[2].item()


def answers_mutually_entail(
    a: str,
    b: str,
    tokenizer,
    model,
    device: str,
    entailment_threshold: float = 0.5,
    question: str | None = None,
) -> bool:
    """Bidirectional entailment — semantic equivalence in the proposal."""
    pa, hb = _format_pair(a, b, question)
    pb, ha = _format_pair(b, a, question)

    a_to_b = _entailment_prob(pa, hb, tokenizer, model, device)
    b_to_a = _entailment_prob(pb, ha, tokenizer, model, device)
    return a_to_b >= entailment_threshold and b_to_a >= entailment_threshold


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def cluster_answers_nli(
    answers: list[str],
    tokenizer,
    model,
    device: str,
    entailment_threshold: float = 0.5,
    question: str | None = None,
    use_transitive_closure: bool = True,
) -> list[int]:
    """
    Cluster by bidirectional entailment.

    use_transitive_closure=True (default): union-find over all mutually
    entailing pairs — if A~B and B~C then A,B,C share one cluster.

    use_transitive_closure=False: greedy representative clustering (faster
    approximation, order-dependent).
    """
    n = len(answers)
    if n == 0:
        return []
    if n == 1:
        return [0]

    if use_transitive_closure:
        uf = _UnionFind(n)
        for i in range(n):
            for j in range(i + 1, n):
                if answers_mutually_entail(
                    answers[i],
                    answers[j],
                    tokenizer,
                    model,
                    device,
                    entailment_threshold,
                    question=question,
                ):
                    uf.union(i, j)

        roots = [uf.find(i) for i in range(n)]
        root_to_label = {r: idx for idx, r in enumerate(dict.fromkeys(roots))}
        return [root_to_label[r] for r in roots]

    # Greedy fallback
    labels = [-1] * n
    representatives: list[int] = []
    next_cluster = 0

    for i, answer in enumerate(answers):
        placed = False
        for cluster_id, rep_idx in enumerate(representatives):
            if answers_mutually_entail(
                answers[rep_idx],
                answer,
                tokenizer,
                model,
                device,
                entailment_threshold,
                question=question,
            ):
                labels[i] = cluster_id
                placed = True
                break
        if not placed:
            labels[i] = next_cluster
            representatives.append(i)
            next_cluster += 1

    return labels
