from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# from semantic_entropy.datasets import load_benchmark


class HiddenStateVarianceScorer:
    def __init__(
        self,
        model_name: str,
        torch_dtype=torch.float16,
        device_map="auto",
        layer_start: int = 1,
        layer_end: int | None = None,
        normalize_hidden: bool = True,
    ):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map=device_map,
        )
        self.model.eval()

        self.layer_start = layer_start
        self.layer_end = layer_end
        self.normalize_hidden = normalize_hidden

    def _score_hidden_states(self, generation_hidden_states):
        token_scores = []

        for step_hidden in generation_hidden_states:
            selected = step_hidden[self.layer_start:self.layer_end]

            # [num_layers, batch, hidden_dim]
            H = torch.stack(selected, dim=0)

            # batch size = 1
            H = H[:, 0, :]

            if self.normalize_hidden:
                H = F.normalize(H, p=2, dim=-1)

            centroid = H.mean(dim=0)
            dispersion = ((H - centroid.unsqueeze(0)) ** 2).sum(dim=-1).mean()

            token_scores.append(dispersion)

        token_scores = torch.stack(token_scores)
        return token_scores

    @torch.no_grad()
    def score(
        self,
        question: str,
        context: str | None = None,
        max_new_tokens: int = 64,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_p: float = 1.0,
    ):
        prompt = question
        if context:
            prompt = f"{context.strip()}\n\nQuestion: {question}\nAnswer:"
        else:
            prompt = f"Question: {question}\nAnswer:"

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
        )

        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        prompt_len = inputs["input_ids"].shape[1]

        gen_kwargs = {
            **inputs,
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "return_dict_in_generate": True,
            "output_hidden_states": True,
            "pad_token_id": self.tokenizer.eos_token_id,
        }

        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p

        generated = self.model.generate(**gen_kwargs)

        generated_ids = generated.sequences
        token_scores = self._score_hidden_states(generated.hidden_states)

        s_var = token_scores.mean()

        prediction = self.tokenizer.decode(
            generated_ids[0][prompt_len:],
            skip_special_tokens=True,
        ).strip()

        return {
            "prediction": prediction,
            "s_var": float(s_var.detach().cpu()),
            "hidden_state_variance": float(s_var.detach().cpu()),
            "token_scores": token_scores.detach().cpu().tolist(),
            "num_generated_tokens": len(token_scores),
        }


def save_json(results, path):
    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def save_signals_csv(results, path):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["question_id", "s_var", "hidden_state_variance", "prediction"],
        )
        writer.writeheader()

        for r in results:
            writer.writerow({
                "question_id": r["question_id"],
                "s_var": r["s_var"],
                "hidden_state_variance": r["hidden_state_variance"],
                "prediction": r["prediction"],
            })


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--benchmark", choices=["triviaqa", "coqa", "json"], default="json")
    parser.add_argument("--questions", type=str, default="../data/questions_benchmark.json")
    parser.add_argument("--max-samples", type=int, default=50)
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--layer-start", type=int, default=1)
    parser.add_argument("--layer-end", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)

    args = parser.parse_args()

    with open(args.questions, "r", encoding="utf-8") as f:
        questions = json.load(f)

    if args.max_samples:
        questions = questions[:args.max_samples]
        scorer = HiddenStateVarianceScorer(
            model_name=args.model,
            layer_start=args.layer_start,
            layer_end=args.layer_end,
        )

    results = []

    for item in tqdm(questions, desc="Computing s_var"):
        out = scorer.score(
            question=item["question"],
            context=item.get("context"),
            max_new_tokens=args.max_new_tokens,
        )

        results.append({
            "question_id": item.get("question_id"),
            "question": item["question"],
            "gold_answers": item.get("gold_answers", []),
            "benchmark": item.get("benchmark", args.benchmark),
            "model": args.model,
            **out,
        })

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir) if args.output_dir else PROJECT_ROOT / "results" / args.benchmark
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / f"s_var_{stamp}.json"
    csv_path = out_dir / f"s_var_signals_{stamp}.csv"

    save_json(results, json_path)
    save_signals_csv(results, csv_path)

    print(f"Results: {json_path}")
    print(f"Signals: {csv_path}")


if __name__ == "__main__":
    main()

