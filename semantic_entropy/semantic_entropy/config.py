"""Default settings aligned with the Team 1 proposal (April 2026)."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class SemanticEntropyConfig:
    """
    Observable signal s_sem(x) for latent aggregation (Eq. 10 in proposal).

    Clustering follows Kuhn et al.: bidirectional entailment (NLI) is the
    proposal-default. Embedding clustering is a faster dev approximation.
    """

    generation_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    nli_model: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"

    num_generations: int = 10  # Monte Carlo samples N
    temperature: float = 0.8

    clustering_method: str = "nli"  # "nli" (proposal) | "embedding" (fast dev)
    clustering_threshold: float = 0.25  # embedding mode only
    nli_entailment_threshold: float = 0.5
    condition_on_question: bool = True  # NLI uses question + answer context

    device: str | None = None
    load_llm_4bit: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


# Benchmarks named in proposal evaluation section
SUPPORTED_BENCHMARKS = ("triviaqa", "coqa", "json")
