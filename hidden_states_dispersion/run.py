import json
import torch

all_results = []

for model_name in models:

    scorer = EfficientHSVScorer(model_name)

    for prompt in prompts:

        result = scorer.score(
            prompt,
            max_new_tokens=32
        )

        all_results.append({
            "model": model_name,
            "prompt": prompt,
            "generated_text": result["generated_text"],
            "hsv_score": result["hsv_score"],
            "token_scores": result["token_scores"],
        })

    del scorer
    torch.cuda.empty_cache()

with open("hidden_state_variance_results.json", "w") as f:
    json.dump(all_results, f, indent=2)