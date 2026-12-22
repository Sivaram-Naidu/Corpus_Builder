#!/usr/bin/env python3
"""Fine-tune a model on the CorpusForge dataset in ./data (generated training kit).

    python train.py                  # Unsloth if installed and an NVIDIA GPU is present, else TRL + PEFT
    python train.py --backend hf     # plain Hugging Face TRL + PEFT (NVIDIA, Apple GPU or CPU)
    python train.py --max-steps 5    # quick smoke test before a long run

Settings come from kit_config.json (written by CorpusForge); flags override them.
The result: outputs/adapter (LoRA adapter), and unless --no-export, a merged
model and/or GGUF file plus an Ollama Modelfile.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "kit_config.json").read_text(encoding="utf-8"))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", choices=["auto", "unsloth", "hf"], default="auto")
    p.add_argument("--model", default=None, help="Hugging Face model id or local path (default: from kit_config.json)")
    p.add_argument("--epochs", type=float, default=CFG["epochs"])
    p.add_argument("--max-steps", type=int, default=-1, help="stop after N optimizer steps (smoke test)")
    p.add_argument("--learning-rate", type=float, default=CFG["learning_rate"])
    p.add_argument("--batch-size", type=int, default=CFG["batch_size"])
    p.add_argument("--grad-accum", type=int, default=CFG["grad_accum"])
    p.add_argument("--max-seq-length", type=int, default=CFG["max_seq_length"])
    p.add_argument("--output-dir", default=str(HERE / "outputs"))
    p.add_argument("--no-export", action="store_true", help="only save the LoRA adapter")
    return p.parse_args()


def pick_backend(choice: str) -> str:
    if choice != "auto":
        return choice
    try:
        import torch

        if not torch.cuda.is_available():
            return "hf"
    except ImportError:
        return "hf"
    try:
        import unsloth  # noqa: F401  (must be imported before trl/transformers so its patches apply)

        return "unsloth"
    except Exception:
        return "hf"


def precision() -> dict[str, bool]:
    import torch

    if torch.cuda.is_available():
        bf16 = torch.cuda.is_bf16_supported()
        return {"bf16": bf16, "fp16": not bf16}
    return {"bf16": False, "fp16": False}  # CPU and Apple GPU (MPS): full precision


def load_splits():
    from datasets import load_dataset

    files = {}
    for split in ("train", "validation"):
        stem = CFG["split_files"].get(split)
        if stem and (HERE / "data" / f"{stem}.parquet").exists():
            files[split] = str(HERE / "data" / f"{stem}.parquet")
    ds = load_dataset("parquet", data_files=files)
    return ds["train"], (ds["validation"] if "validation" in ds else None)


def load_model(backend: str, model_id: str, max_len: int):
    if backend == "unsloth":
        from unsloth import FastLanguageModel

        if CFG["kind"] == "dpo":
            try:  # older Unsloth releases needed this before DPOTrainer; newer ones patch automatically
                from unsloth import PatchDPOTrainer

                PatchDPOTrainer()
            except ImportError:
                pass
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_id, max_seq_length=max_len, dtype=None, load_in_4bit=CFG["load_in_4bit"],
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=CFG["lora_rank"],
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_alpha=CFG["lora_alpha"],
            lora_dropout=0,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=CFG["seed"],
            max_seq_length=max_len,
        )
        return model, tokenizer, None

    if "bnb-4bit" in model_id:
        sys.exit(
            f"{model_id} is a 4-bit checkpoint for Unsloth on an NVIDIA GPU. With --backend hf use a regular "
            f"model instead, e.g. --model {CFG.get('hf_model') or 'Qwen/Qwen3-1.7B'}"
        )
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype="auto")
    peft_config = LoraConfig(r=CFG["lora_rank"], lora_alpha=CFG["lora_alpha"], lora_dropout=0.0,
                             target_modules="all-linear", task_type="CAUSAL_LM")
    return model, tokenizer, peft_config


def write_modelfile(out: Path) -> None:
    ggufs = sorted(out.rglob("*.gguf"), key=lambda p: p.stat().st_size)
    if not ggufs:
        return
    gguf = ggufs[0]  # the smallest (quantized) one
    modelfile = HERE / "Modelfile"
    modelfile.write_text(f"FROM ./{gguf.relative_to(HERE).as_posix()}\n", encoding="utf-8")
    print(f"\nOllama: ollama create {CFG['model_name']} -f Modelfile && ollama run {CFG['model_name']}")


def main() -> None:
    args = parse_args()
    backend = pick_backend(args.backend)
    model_id = args.model or (CFG["base_model"] if backend == "unsloth" else CFG.get("hf_model") or CFG["base_model"])
    print(f"Backend: {backend} | model: {model_id} | task: {CFG['kind']} | rows: {CFG['train_rows']}")
    train, evals = load_splits()
    model, tokenizer, peft_config = load_model(backend, model_id, args.max_seq_length)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    out = Path(args.output_dir)
    common = dict(
        output_dir=str(out / "checkpoints"),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        lr_scheduler_type="linear",
        logging_steps=CFG["logging_steps"],
        save_strategy="no",
        eval_strategy="epoch" if evals is not None else "no",
        report_to="none",
        seed=CFG["seed"],
        **precision(),
    )
    if CFG["kind"] == "dpo":
        from trl import DPOConfig, DPOTrainer

        trainer = DPOTrainer(
            model=model, ref_model=None,
            args=DPOConfig(beta=CFG["beta"], max_length=args.max_seq_length, **common),
            train_dataset=train, eval_dataset=evals, processing_class=tokenizer, peft_config=peft_config,
        )
    else:
        from trl import SFTConfig, SFTTrainer

        trainer = SFTTrainer(
            model=model,
            args=SFTConfig(max_length=args.max_seq_length, packing=False, dataset_text_field="text", **common),
            train_dataset=train, eval_dataset=evals, processing_class=tokenizer, peft_config=peft_config,
        )
    trainer.train()

    adapter = out / "adapter"
    trainer.save_model(str(adapter))
    tokenizer.save_pretrained(str(adapter))
    print(f"\nLoRA adapter saved to {adapter}")
    if args.no_export or not CFG["export_gguf"]:
        return

    if backend == "unsloth":
        try:
            trainer.model.save_pretrained_gguf(str(out / "gguf"), tokenizer, quantization_method="q4_k_m")
        except Exception as exc:  # GGUF export compiles llama.cpp; report and keep the adapter
            print(f"GGUF export failed ({exc}). The adapter is saved; see README, 'Export'.")
    else:
        merged = trainer.model.merge_and_unload()
        merged.save_pretrained(str(out / "merged"))
        tokenizer.save_pretrained(str(out / "merged"))
        print(f"Merged model saved to {out / 'merged'}. Convert it to GGUF for Ollama with llama.cpp (README, 'Export').")
    write_modelfile(out)


if __name__ == "__main__":
    main()
