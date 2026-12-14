"""Optional offline benchmark. Supply local SmolLM2 and MiniLM directories."""

import json
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from waybe_neuralcache import NeuralCache
from waybe_neuralcache.providers import MiniLM


def main(model_dir: str, encoder_dir: str) -> None:
    name = "HuggingFaceTB/SmolLM2-135M-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_dir, local_files_only=True, dtype=torch.float16, use_safetensors=True
        )
        .to("cuda")
        .eval()
    )
    encoder = MiniLM(encoder_dir)
    calls = []

    @torch.inference_mode()
    def generate(r):
        messages = [
            {"role": "system", "content": r["system"]},
            {"role": "user", "content": r["prompt"]},
        ]
        ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
        ).to("cuda")
        result = model.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=8,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        calls.append(1)
        return tokenizer.decode(result[0, ids.shape[1] :], skip_special_tokens=True)

    items = []
    for i in range(16):
        for k, (question, label) in enumerate(
            [
                ("How do I reset my password?", 0),
                ("How do I reset my password?", 0),
                ("How can I change my password?", 0),
                ("How do I reset my username?", 1),
                ("Reset my password in 10 days", 2),
                ("Reset my password in 11 days", 3),
                ("How do I not reset my password?", 4),
                ("How do I reset my username?", 1),
            ]
        ):
            items.append(
                (
                    dict(
                        model=name,
                        version="12fd25f",
                        system=f"Help desk ticket {i}. Be concise.",
                        prompt=question,
                        max_tokens=8,
                        temperature=0,
                    ),
                    label,
                )
            )
    generate(items[0][0])
    encoder(items[0][0]["prompt"])
    results = []
    for mode in ("off", "exact", "semantic", "both"):
        c = NeuralCache(
            embed=encoder if mode in ("semantic", "both") else None,
            embedding_id="minilm-v2",
            threshold=0.82,
            exact=mode != "semantic",
        )
        calls.clear()
        outputs = []
        wrong = 0
        torch.cuda.synchronize()
        start = time.perf_counter()
        for r, label in items:

            def compute(request, target=label):
                return {"answer": generate(request), "intent": target}

            value = compute(r) if mode == "off" else c.get_or_compute(r, compute)
            wrong += label != value["intent"]
            outputs.append(value["answer"])
        torch.cuda.synchronize()
        dt = time.perf_counter() - start
        if mode == "off":
            baseline = outputs
        differences = sum(x != y for x, y in zip(outputs, baseline))
        s = c.stats()
        results.append(
            dict(
                mode=mode,
                seconds=dt,
                calls=len(calls),
                avoided=len(items) - len(calls),
                exact=s.get("exact", 0),
                semantic=s.get("semantic", 0),
                false_intent=wrong,
                different_text=differences,
                mean_lookup_ms=s["mean_lookup_ms"] if mode != "off" else None,
            )
        )
        c.close()
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
