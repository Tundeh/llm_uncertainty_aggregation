"""
Run s_sem(x) on TriviaQA or CoQA (proposal evaluation benchmarks).

  python scripts/run_benchmark.py --benchmark triviaqa --max-samples 50
  python scripts/run_benchmark.py --benchmark coqa --max-samples 50
  python scripts/run_benchmark.py --benchmark json --questions data/questions.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from semantic_entropy.config import SemanticEntropyConfig  # noqa: E402
from semantic_entropy.datasets import load_benchmark  # noqa: E402
from semantic_entropy.device_utils import get_torch_device, print_device_info  # noqa: E402
from semantic_entropy.evaluation import summarize_evaluation  # noqa: E402
from semantic_entropy.pipeline import SemanticEntropyPipeline  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Semantic Entropy on QA benchmarks")
    parser.add_argument(
        "--benchmark",
        choices=["triviaqa", "coqa", "json"],
        default="json",
    )
    parser.add_argument("--questions", type=str, default=None)
    parser.add_argument("--max-samples", type=int, default=50)
    parser.add_argument("--num-generations", type=int, default=10)
    parser.add_argument("--clustering", choices=["nli", "embedding"], default="nli")
    parser.add_argument("--cache-dir", type=str, default="cache/generations")
    parser.add_argument("--generation-model", type=str, default=None)
    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default=None,
        help="Force device (default: cuda if available)",
    )
    args = parser.parse_args()

    device = get_torch_device(args.device)

    questions = load_benchmark(
        args.benchmark,
        path=args.questions or str(PROJECT_ROOT / "data" / "questions.json"),
        max_samples=args.max_samples,
    )

    config = SemanticEntropyConfig(
        num_generations=args.num_generations,
        clustering_method=args.clustering,
        device=device,
    )
    if args.generation_model:
        config.generation_model = args.generation_model

    print_device_info(config.device)

    pipeline = SemanticEntropyPipeline(
        config=config,
        cache_dir=args.cache_dir,
    )

    print(f"\nRunning {len(questions)} questions from {args.benchmark}...")
    print(f"  generations/question: {config.num_generations}")
    print(f"  clustering:           {config.clustering_method}\n")

    from tqdm import tqdm

    results = []
    for item in tqdm(questions, desc="Questions"):
        results.append(
            pipeline.run(
                item["question"],
                question_id=item.get("question_id"),
                gold_answers=item.get("gold_answers"),
                context=item.get("context"),
            )
        )

    for r, q in zip(results, questions):
        r["benchmark"] = q.get("benchmark", args.benchmark)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = PROJECT_ROOT / "results" / args.benchmark
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / f"s_sem_{stamp}.json"
    signals_path = out_dir / f"s_sem_signals_{stamp}.csv"
    metrics_path = out_dir / f"metrics_{stamp}.json"

    pipeline.save_results(results, json_path=json_path, signals_csv_path=signals_path)

    metrics = summarize_evaluation(results)
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nResults: {json_path}")
    print(f"Signals: {signals_path}")
    print(f"Metrics: {metrics_path}")
    print("\nEvaluation summary (proposal metrics):")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
