# Semantic Entropy — Team 1 proposal implementation

Observable signal **s_sem(x)** for the latent uncertainty framework (April 2026 proposal).

## Alignment with the proposal

| Proposal element | Implementation |
|------------------|----------------|
| Eq. (1) SE(x) = −Σ p(c\|x) log p(c\|x) | `semantic_entropy/entropy.py` → `compute_semantic_entropy()` |
| Eq. (2) Monte Carlo p̂(c\|x) = (1/N) Σ 1[s^(i)=c] | `estimate_cluster_probabilities()` + N sampled generations |
| Bidirectional entailment clustering | **Default** `clustering_method="nli"` |
| Signal for aggregation Eq. (10) | Output field **`s_sem`** in `results/s_sem_signals.csv` |
| PRR on TriviaQA / CoQA | `scripts/run_benchmark.py` + `evaluation.py` |
| Practical utility (failure correlation) | AUROC + Spearman in `summarize_evaluation()` |

**Not in your scope (teammates):** s_risk (CoCoA), s_var (hidden-state variance), ELBO aggregation.

## Pipeline

```text
Input x
  → N Monte Carlo generations s^(i)  (LLM sampling)
  → Semantic clusters C via bidirectional NLI (default)
  → p̂(c|x) = count(cluster c) / N
  → s_sem(x) = -Σ_c p̂(c|x) log p̂(c|x)
```

## Quick start

```bash
cd semantic_entropy
pip install -r requirements.txt

# Proposal-default (NLI clustering)
python scripts/run_demo.py

# Fast dev mode (embedding approximation only)
python scripts/run_demo.py --clustering embedding
```

## Evaluation (proposal Section 4)

```bash
# TriviaQA subset (downloads via HuggingFace datasets)
python scripts/run_benchmark.py --benchmark triviaqa --max-samples 50

# Local labeled JSON
python scripts/run_benchmark.py --benchmark json

# Re-evaluate saved results
python scripts/evaluate_prr.py --results results/triviaqa/s_sem_*.json
```

Metrics printed:
- **PRR** — Prediction Rejection Ratio (comparative performance)
- **AUROC** — failure detection from uncertainty
- **Spearman** — uncertainty vs incorrect answers

## Python API

```python
from semantic_entropy import SemanticEntropyConfig, SemanticEntropyPipeline

config = SemanticEntropyConfig(
    num_generations=10,
    clustering_method="nli",  # proposal default
)
pipeline = SemanticEntropyPipeline(config=config)

result = pipeline.run(
    "What is the capital of France?",
    question_id="q1",
    gold_answers=["Paris"],
)

s_sem_x = result["s_sem"]  # for latent aggregation
```

## Outputs

| File | Purpose |
|------|---------|
| `results/semantic_entropy_results.json` | Full audit trail (answers, clusters, p̂) |
| `results/s_sem_signals.csv` | **Merge with team** — question_id + s_sem |
| `results/<benchmark>/metrics_*.json` | PRR / AUROC / Spearman |

## Caching generations

Tune NLI threshold without re-running the LLM:

```bash
python scripts/run_demo.py --cache-dir cache/generations
# change threshold, re-run — reads cached answers
```

## Clustering modes

| Mode | Flag | Use when |
|------|------|----------|
| **NLI** (default) | `--clustering nli` | Report / proposal-faithful |
| Embedding | `--clustering embedding` | Fast iteration on GPU |

## Models (RTX 5070)

- Generation: `Qwen/Qwen2.5-0.5B-Instruct`
- NLI: `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`
- Embeddings (dev only): `sentence-transformers/all-MiniLM-L6-v2`

## Report pitfalls (include in write-up)

1. Low s_sem + wrong answer → confidently wrong (not uncertain)
2. High s_sem → inconsistent, not necessarily incorrect
3. NLI quality affects clusters (proposal limitation)
4. N too small → unstable p̂(c|x)
