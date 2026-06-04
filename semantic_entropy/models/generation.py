"""Generate multiple diverse answers from a local Hugging Face LLM."""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class AnswerGenerator:
    """
    Sample N different answers for one question using temperature sampling.

    Default model (Qwen2.5-0.5B-Instruct) fits easily on an RTX 5070 (~1 GB VRAM
    in fp16). For slightly better quality, try meta-llama/Llama-3.2-1B-Instruct.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
        device: str | None = None,
        load_in_4bit: bool = False,
        max_new_tokens: int = 64,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = device
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        model_kwargs: dict = {}
        if load_in_4bit:
            model_kwargs["load_in_4bit"] = True
            model_kwargs["device_map"] = "auto"
        else:
            dtype = torch.float16 if device == "cuda" else torch.float32
            model_kwargs["dtype"] = dtype

        self.model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
        if not load_in_4bit:
            self.model.to(device)
        self.model.eval()

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def _build_prompt(self, question: str) -> str:
        messages = [
            {
                "role": "system",
                "content": "Answer the question briefly and directly in one or two sentences.",
            },
            {"role": "user", "content": question},
        ]
        if hasattr(self.tokenizer, "apply_chat_template"):
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        return f"Question: {question}\nAnswer:"

    def generate_answers(
        self,
        question: str,
        n: int = 10,
        temperature: float = 0.8,
        top_p: float = 0.95,
    ) -> list[str]:
        """Return n sampled answers (strings). Sampling diversity drives entropy."""
        prompt = self._build_prompt(question)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        answers: list[str] = []
        for _ in range(n):
            with torch.no_grad():
                output = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    pad_token_id=self.tokenizer.pad_token_id,
                )

            generated = output[0][inputs["input_ids"].shape[1] :]
            text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
            answers.append(text if text else "(empty)")

        return answers
