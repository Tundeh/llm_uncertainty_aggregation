"""End-to-end Semantic Entropy: observable signal s_sem(x) for the latent framework."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from semantic_entropy.cache import load_cached_answers, save_cached_answers
from semantic_entropy.clustering import (
    cluster_embeddings,
    embed_answers,
    load_embedding_model,
)
from semantic_entropy.config import SemanticEntropyConfig
from semantic_entropy.correctness import answer_matches_gold, pick_majority_answer
from semantic_entropy.entropy import (
    cluster_counts,
    compute_semantic_entropy,
    estimate_cluster_probabilities,
    normalized_semantic_entropy,
)
from semantic_entropy.io_utils import save_csv, save_json, save_signals_csv
from models.generation import AnswerGenerator

ClusteringMethod = Literal["nli", "embedding"]


class SemanticEntropyPipeline:
    """
    Proposal-aligned Semantic Entropy (Kuhn et al.; Team 1 proposal Eq. 1-2).

    Pipeline:
      1. Monte Carlo: sample N generations s^(i) ~ p(y|x)
      2. Cluster into semantic equivalence classes C (bidirectional NLI by default)
      3. p_hat(c|x) = (1/N) sum_i 1[s^(i) in c]
      4. s_sem(x) = -sum_c p_hat(c|x) log p_hat(c|x)

    Output field `s_sem` is the signal for latent aggregation (Eq. 10).
    """

    def __init__(
        self,
        config: SemanticEntropyConfig | None = None,
        *,
        generation_model: str | None = None,
        embedding_model: str | None = None,
        num_generations: int | None = None,
        clustering_method: ClusteringMethod | None = None,
        clustering_threshold: float | None = None,
        temperature: float | None = None,
        use_nli_clustering: bool | None = None,  # legacy: True -> nli
        nli_model: str | None = None,
        nli_entailment_threshold: float | None = None,
        condition_on_question: bool | None = None,
        device: str | None = None,
        load_llm_4bit: bool = False,
        cache_dir: str | Path | None = None,
    ):
        import torch

        self.config = config or SemanticEntropyConfig()

        # Allow overrides (backward compatible with old API)
        if generation_model:
            self.config.generation_model = generation_model
        if embedding_model:
            self.config.embedding_model = embedding_model
        if num_generations is not None:
            self.config.num_generations = num_generations
        if clustering_threshold is not None:
            self.config.clustering_threshold = clustering_threshold
        if temperature is not None:
            self.config.temperature = temperature
        if nli_model:
            self.config.nli_model = nli_model
        if nli_entailment_threshold is not None:
            self.config.nli_entailment_threshold = nli_entailment_threshold
        if condition_on_question is not None:
            self.config.condition_on_question = condition_on_question
        if use_nli_clustering is not None:
            self.config.clustering_method = "nli" if use_nli_clustering else "embedding"
        if clustering_method is not None:
            self.config.clustering_method = clustering_method
        if device is not None:
            self.config.device = device
        if load_llm_4bit:
            self.config.load_llm_4bit = load_llm_4bit

        if self.config.device is None:
            self.config.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.cache_dir = Path(cache_dir) if cache_dir else None

        self.generator = AnswerGenerator(
            model_name=self.config.generation_model,
            device=self.config.device,
            load_in_4bit=self.config.load_llm_4bit,
        )

        self._embedding_model = None
        self._nli_tokenizer = None
        self._nli_model = None

    @property
    def num_generations(self) -> int:
        return self.config.num_generations

    @property
    def clustering_threshold(self) -> float:
        return self.config.clustering_threshold

    @property
    def temperature(self) -> float:
        return self.config.temperature

    def _get_embedding_model(self):
        if self._embedding_model is None:
            self._embedding_model = load_embedding_model(
                self.config.embedding_model,
                device=self.config.device,
            )
        return self._embedding_model

    def _get_nli(self):
        if self._nli_model is None:
            from semantic_entropy.clustering_nli import load_nli_model

            self._nli_tokenizer, self._nli_model, _ = load_nli_model(
                self.config.nli_model,
                device=self.config.device,
            )
        return self._nli_tokenizer, self._nli_model

    def _get_answers(
        self,
        question: str,
        question_id: str | None,
        context: str | None = None,
    ) -> list[str]:
        qid = question_id or "unknown"
        if self.cache_dir:
            cached = load_cached_answers(self.cache_dir, qid)
            if cached is not None:
                return cached[: self.config.num_generations]

        prompt = question
        if context:
            prompt = f"{context.strip()}\n\nQuestion: {question}"

        answers = self.generator.generate_answers(
            prompt,
            n=self.config.num_generations,
            temperature=self.config.temperature,
        )

        if self.cache_dir:
            save_cached_answers(self.cache_dir, qid, question, answers)

        return answers

    def _cluster(
        self,
        answers: list[str],
        question: str,
    ) -> list[int]:
        if self.config.clustering_method == "nli":
            from semantic_entropy.clustering_nli import cluster_answers_nli

            tokenizer, model = self._get_nli()
            q_ctx = question if self.config.condition_on_question else None
            return cluster_answers_nli(
                answers,
                tokenizer,
                model,
                self.config.device,
                entailment_threshold=self.config.nli_entailment_threshold,
                question=q_ctx,
            )

        embeddings = embed_answers(answers, self._get_embedding_model())
        return cluster_embeddings(
            embeddings,
            distance_threshold=self.config.clustering_threshold,
        )

    def run(
        self,
        question: str,
        question_id: str | None = None,
        gold_answers: list[str] | None = None,
        context: str | None = None,
        answers: list[str] | None = None,
    ) -> dict:
        """
        Compute s_sem(x) for one input.

        If `answers` is provided, skip generation (for tuning clustering only).
        If `gold_answers` is provided, add correctness labels for evaluation.
        """
        if answers is None:
            answers = self._get_answers(question, question_id, context=context)

        labels = self._cluster(answers, question)
        n = self.config.num_generations

        s_sem = compute_semantic_entropy(labels, num_generations=n)
        p_hat = estimate_cluster_probabilities(labels, num_generations=n)

        result = {
            "question_id": question_id,
            "question": question,
            "answers": answers,
            "cluster_labels": labels,
            "cluster_counts": cluster_counts(labels),
            "cluster_probabilities": {str(k): round(v, 4) for k, v in p_hat.items()},
            "semantic_entropy": round(s_sem, 4),
            "s_sem": round(s_sem, 4),
            "s_sem_normalized": round(normalized_semantic_entropy(labels, n), 4),
            "num_generations": n,
            "num_clusters": len(set(labels)) if labels else 0,
            "clustering_method": self.config.clustering_method,
            "config": self.config.to_dict(),
        }

        if gold_answers:
            majority = pick_majority_answer(answers)
            result["majority_answer"] = majority
            result["is_correct"] = answer_matches_gold(majority, gold_answers)

        return result

    def run_batch(
        self,
        questions: list[dict],
        id_key: str = "question_id",
        text_key: str = "question",
    ) -> list[dict]:
        results = []
        for item in questions:
            results.append(
                self.run(
                    item[text_key],
                    question_id=item.get(id_key),
                    gold_answers=item.get("gold_answers"),
                    context=item.get("context"),
                )
            )
        return results

    @staticmethod
    def save_results(
        results: list[dict] | dict,
        json_path: str | Path | None = None,
        csv_path: str | Path | None = None,
        signals_csv_path: str | Path | None = None,
    ) -> None:
        """Save full results + team-ready s_sem signal file."""
        if json_path:
            save_json(results, json_path)
        if csv_path:
            if isinstance(results, dict):
                results = [results]
            save_csv(results, csv_path)
        if signals_csv_path:
            if isinstance(results, dict):
                results = [results]
            save_signals_csv(results, signals_csv_path)
