"""
Run Semantic Entropy on sample questions (proposal-default: NLI clustering).

  python scripts/run_demo.py
  python scripts/run_demo.py --clustering embedding   # fast dev mode
  python scripts/run_demo.py --cache-dir cache/generations
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from semantic_entropy.config import SemanticEntropyConfig  # noqa: E402
from semantic_entropy.pipeline import SemanticEntropyPipeline  # noqa: E402


def main():
    parser = argparse.ArgumentParser(
        description="Semantic Entropy s_sem(x) — proposal-aligned pipeline"
    )
    parser.add_argument(
        "--questions",
        type=str,
        default=str(PROJECT_ROOT / "data" / "questions.json"),
    )
    parser.add_argument("--num-generations", type=int, default=10)
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument(
        "--clustering",
        choices=["nli", "embedding"],
        default="nli",
        help="nli = proposal default (bidirectional entailment)",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    parser.add_argument(
        "--generation-model",
        type=str,
        default="Qwen/Qwen2.5-0.5B-Instruct",
    )
    parser.add_argument("--nli-threshold", type=float, default=0.5)
    parser.add_argument(
        "--no-question-context",
        action="store_true",
        help="Disable question-conditioned NLI premises",
    )
    parser.add_argument("--single", type=str, default=None)
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Cache LLM generations (tune clustering without re-generating)",
    )
    args = parser.parse_args()

    config = SemanticEntropyConfig(
        generation_model=args.generation_model,
        embedding_model=args.embedding_model,
        num_generations=args.num_generations,
        clustering_method=args.clustering,
        clustering_threshold=args.threshold,
        nli_entailment_threshold=args.nli_threshold,
        condition_on_question=not args.no_question_context,
    )

    pipeline = SemanticEntropyPipeline(
        config=config,
        cache_dir=args.cache_dir,
    )

    if args.single:
        results = [pipeline.run(args.single, question_id="demo")]
    else:
        with open(args.questions, encoding="utf-8") as f:
            questions = json.load(f)
        results = pipeline.run_batch(questions)

    out_json = PROJECT_ROOT / "results" / "semantic_entropy_results.json"
    out_csv = PROJECT_ROOT / "results" / "semantic_entropy_results.csv"
    out_signals = PROJECT_ROOT / "results" / "s_sem_signals.csv"
    pipeline.save_results(
        results,
        json_path=out_json,
        csv_path=out_csv,
        signals_csv_path=out_signals,
    )

    print(f"Clustering: {config.clustering_method} (proposal default: nli)")
    print(f"Saved to:\n  {out_json}\n  {out_csv}\n  {out_signals}\n")

    for r in results:
        print(f"[{r.get('question_id')}] {r['question'][:70]}...")
        print(f"  s_sem(x)       = {r['s_sem']}")
        print(f"  num_clusters   = {r['num_clusters']}")
        print(f"  p_hat(c|x)     = {r.get('cluster_probabilities')}")
        if "is_correct" in r:
            print(f"  is_correct     = {r['is_correct']}")
        print()


if __name__ == "__main__":
    main()
