#!/usr/bin/env python3
"""Score a model on the CorpusForge evaluation set (eval/test.jsonl).

Runs the model on each item's `input` and compares the answer with
`expected_output`: exact match, "contains the reference", and token F1
(SQuAD-style normalisation). Run it on the base model and on the fine-tuned
one to see what training changed.

    # Apple Silicon Mac (MLX)
    python evaluate.py --backend mlx --model <base model> --label base
    python evaluate.py --backend mlx --model <base model> --adapter adapters --label tuned
    # NVIDIA / CPU (Hugging Face Transformers)
    python evaluate.py --backend hf --model <base model> --adapter outputs/adapter --label tuned

Results: results/<label>.jsonl (one line per item) and results/<label>_summary.json.
Exact match is strict; for long answers read the results or use an LLM judge.
"""

from __future__ import annotations

import argparse
import json
import re
import string
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def normalize(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def f1(prediction: str, reference: str) -> float:
    pred, ref = normalize(prediction).split(), normalize(reference).split()
    common = Counter(pred) & Counter(ref)
    same = sum(common.values())
    if not pred or not ref or not same:
        return float(pred == ref)
    precision, recall = same / len(pred), same / len(ref)
    return 2 * precision * recall / (precision + recall)


def strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def chat_prompt(tokenizer, text: str) -> str:
    if not getattr(tokenizer, "chat_template", None):
        return text
    messages = [{"role": "user", "content": text}]
    try:  # Qwen3-style templates: answer directly instead of thinking first
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False,
                                             enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def mlx_answerer(model_id: str, adapter: str | None, max_tokens: int):
    from mlx_lm import generate, load

    model, tokenizer = load(model_id, adapter_path=adapter)
    return lambda text: generate(model, tokenizer, prompt=chat_prompt(tokenizer, text), max_tokens=max_tokens,
                                 verbose=False)


def hf_answerer(model_id: str, adapter: str | None, max_tokens: int):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(adapter or model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype="auto")
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.to(device).eval()

    def answer(text: str) -> str:
        enc = tokenizer(chat_prompt(tokenizer, text), return_tensors="pt", add_special_tokens=False).to(device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_tokens, do_sample=False,
                                 pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
        return tokenizer.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)

    return answer


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", choices=["mlx", "hf"], required=True)
    p.add_argument("--model", required=True, help="base model id or path")
    p.add_argument("--adapter", default=None, help="LoRA adapter folder (leave out to score the base model)")
    p.add_argument("--items", default=str(HERE / "eval" / "test.jsonl"))
    p.add_argument("--label", default=None, help="name for the results files")
    p.add_argument("--limit", type=int, default=None, help="only the first N items")
    p.add_argument("--max-tokens", type=int, default=256)
    args = p.parse_args()

    items = [json.loads(line) for line in Path(args.items).read_text(encoding="utf-8").splitlines() if line.strip()]
    items = items[: args.limit] if args.limit else items
    make = mlx_answerer if args.backend == "mlx" else hf_answerer
    answer = make(args.model, args.adapter, args.max_tokens)
    label = args.label or ("tuned" if args.adapter else "base")
    results_dir = HERE / "results"
    results_dir.mkdir(exist_ok=True)

    scores = {"exact": 0.0, "contains": 0.0, "f1": 0.0}
    with (results_dir / f"{label}.jsonl").open("w", encoding="utf-8") as fh:
        for n, item in enumerate(items, start=1):
            prediction = strip_thinking(answer(item["input"]))
            ref = item["expected_output"]
            row = {
                "id": item.get("id"), "input": item["input"], "expected_output": ref, "prediction": prediction,
                "exact": float(normalize(prediction) == normalize(ref)),
                "contains": float(bool(normalize(ref)) and normalize(ref) in normalize(prediction)),
                "f1": round(f1(prediction, ref), 4),
            }
            for key in scores:
                scores[key] += row[key]
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"[{n}/{len(items)}] f1={row['f1']:.2f}  {item['input'][:60]!r}")

    total = max(len(items), 1)
    summary = {"label": label, "model": args.model, "adapter": args.adapter, "items": len(items),
               **{k: round(v / total, 4) for k, v in scores.items()}}
    (results_dir / f"{label}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
