"""
Evaluate saved s_sem results: PRR, AUROC, Spearman (proposal comparative performance).

  python scripts/evaluate_prr.py --results results/triviaqa/s_sem_20260101.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from semantic_entropy.evaluation import summarize_evaluation  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Evaluate s_sem on labeled results")
    parser.add_argument("--results", type=str, required=True)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    path = Path(args.results)
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = [data]

    metrics = summarize_evaluation(data)
    print(json.dumps(metrics, indent=2))

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"\nSaved metrics to {out}")


if __name__ == "__main__":
    main()
