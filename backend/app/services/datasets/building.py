"""Split, validate and export training rows (Hugging Face Datasets).

* Splitting is by source document, so the chunks of one document never land in
  both train and validation (that would leak and flatter validation loss).
* Every split is materialised as a typed `datasets.Dataset`: the schema for
  the chosen format is enforced by Arrow, and the files are written by
  Datasets itself (JSONL and, for the Hugging Face target, Parquet).
* Each export is a folder laid out for its trainer, with a README that has
  the matching commands, a machine-readable report, and provenance files
  that map every row back to its document."""

from __future__ import annotations

import json
import random
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import datasets
from datasets import Dataset, Features, List, Value

from app.schemas.dataset import DPO_FORMATS, EVAL_FORMATS, FORMAT_LABELS, SFT_FORMATS, TARGET_LABELS, DatasetRequest
from app.services.datasets.formatting import Row

datasets.disable_progress_bars()

CHARS_PER_TOKEN = 4  # rough English average; real counts need the target model's tokenizer
LONG_ROW_TOKENS = 2048  # mlx_lm.lora's default --max-seq-length

_MESSAGE = {"role": Value("string"), "content": Value("string")}
FEATURES: dict[str, Features] = {
    "cpt_text": Features({"text": Value("string")}),
    "sft_messages": Features({"messages": List(_MESSAGE)}),
    "sft_prompt_completion": Features({"prompt": Value("string"), "completion": Value("string")}),
    "sft_alpaca": Features({"instruction": Value("string"), "input": Value("string"), "output": Value("string")}),
    "dpo_standard": Features({"prompt": Value("string"), "chosen": Value("string"), "rejected": Value("string")}),
    "dpo_conversational": Features({"prompt": List(_MESSAGE), "chosen": List(_MESSAGE), "rejected": List(_MESSAGE)}),
    "eval_qa": Features({"id": Value("string"), "input": Value("string"), "expected_output": Value("string")}),
}
# Split names each trainer expects.
SPLIT_FILES: dict[str, dict[str, str]] = {
    "mlx": {"train": "train", "validation": "valid", "test": "test"},
    "hf": {"train": "train", "validation": "validation", "test": "test"},
    "openai": {"train": "train", "validation": "validation", "test": "test"},
}


@dataclass
class Splits:
    rows: dict[str, list[Row]]
    level: str  # "document" or "row"
    warnings: list[str] = field(default_factory=list)


def split_rows(rows: list[Row], request: DatasetRequest) -> Splits:
    """Assign rows to train/validation/test, keeping each document in one split."""
    want = {"validation": request.validation_fraction, "test": request.test_fraction}
    out: dict[str, list[Row]] = {"train": [], "validation": [], "test": []}
    if not any(want.values()):
        out["train"] = list(rows)
        return Splits(out, "document")

    groups: dict[str, list[Row]] = {}
    for row in rows:
        groups.setdefault(row.document_id, []).append(row)
    rng = random.Random(request.seed)
    warnings: list[str] = []

    needed = 1 + sum(1 for f in want.values() if f > 0)
    if len(groups) >= max(needed, 3):
        keys = list(groups)
        rng.shuffle(keys)
        counts = {name: max(1, round(frac * len(keys))) if frac > 0 else 0 for name, frac in want.items()}
        while counts["validation"] + counts["test"] >= len(keys):  # always leave training documents
            largest = max(counts, key=lambda n: counts[n])
            counts[largest] -= 1
        cursor = 0
        for name in ("test", "validation"):
            for key in keys[cursor : cursor + counts[name]]:
                out[name].extend(groups[key])
            cursor += counts[name]
        for key in keys[cursor:]:
            out["train"].extend(groups[key])
        return Splits(out, "document", warnings)

    # Too few documents to split by document: split rows instead, and say so.
    shuffled = list(rows)
    rng.shuffle(shuffled)
    counts = {name: max(1, round(frac * len(shuffled))) if frac > 0 else 0 for name, frac in want.items()}
    while counts["validation"] + counts["test"] >= len(shuffled) and any(counts.values()):
        largest = max(counts, key=lambda n: counts[n])
        counts[largest] -= 1
    cursor = 0
    for name in ("test", "validation"):
        out[name] = shuffled[cursor : cursor + counts[name]]
        cursor += counts[name]
    out["train"] = shuffled[cursor:]
    if len(groups) > 1 or len(rows) > 1:
        warnings.append(
            f"Only {len(groups)} source document(s), so rows were split individually: "
            "chunks of the same document can appear in more than one split."
        )
    return Splits(out, "row", warnings)


def row_chars(data: dict[str, Any]) -> int:
    total = 0
    for key, value in data.items():
        if key == "id":
            continue
        if isinstance(value, str):
            total += len(value)
        elif isinstance(value, list):
            total += sum(len(m.get("content", "")) for m in value if isinstance(m, dict))
    return total


def _stats(rows: list[Row]) -> dict[str, Any]:
    lengths = sorted(row_chars(r.data) for r in rows)
    if not lengths:
        return {"rows": 0, "documents": 0, "chars": 0, "est_tokens": 0}
    total = sum(lengths)
    return {
        "rows": len(lengths),
        "documents": len({r.document_id for r in rows}),
        "chars": total,
        "est_tokens": total // CHARS_PER_TOKEN,
        "avg_chars": round(total / len(lengths)),
        "p95_chars": lengths[min(len(lengths) - 1, int(0.95 * len(lengths)))],
        "max_chars": lengths[-1],
        "rows_over_2048_tokens": sum(1 for n in lengths if n > LONG_ROW_TOKENS * CHARS_PER_TOKEN),
    }


@dataclass
class BuildOutput:
    files: list[Path]  # every file of the export, relative to the folder
    stats: dict[str, Any]
    warnings: list[str]
    samples: dict[str, list[dict[str, Any]]]


def validate_and_export(splits: Splits, request: DatasetRequest, folder: Path, context: dict[str, Any]) -> BuildOutput:
    """Build typed Datasets per split, write the export folder, return its report."""
    features = FEATURES[request.format]
    names = SPLIT_FILES[request.target]
    folder.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    stats: dict[str, Any] = {}
    samples: dict[str, list[dict[str, Any]]] = {}
    warnings = list(splits.warnings)

    for split, rows in splits.rows.items():
        stats[split] = _stats(rows)
        if not rows:
            continue
        # Arrow enforces the format's schema here: a malformed row fails the build.
        dataset = Dataset.from_list([r.data for r in rows], features=features)
        stem = names[split]
        if request.target == "hf":
            (folder / "data").mkdir(exist_ok=True)
            dataset.to_parquet(str(folder / "data" / f"{stem}.parquet"))
            dataset.to_json(str(folder / "data" / f"{stem}.jsonl"), lines=True, force_ascii=False)
            written += [Path("data") / f"{stem}.parquet", Path("data") / f"{stem}.jsonl"]
        else:
            dataset.to_json(str(folder / f"{stem}.jsonl"), lines=True, force_ascii=False)
            written.append(Path(f"{stem}.jsonl"))
        (folder / "provenance").mkdir(exist_ok=True)
        with (folder / "provenance" / f"{stem}.jsonl").open("w", encoding="utf-8") as fh:
            for line_number, row in enumerate(rows, start=1):
                fh.write(json.dumps({"line": line_number, **row.provenance}, ensure_ascii=False) + "\n")
        written.append(Path("provenance") / f"{stem}.jsonl")
        samples[split] = [r.data for r in rows[:3]]

    total = sum(s["rows"] for s in stats.values())
    if request.format in EVAL_FORMATS:
        if total < 30:
            warnings.append(f"Only {total} item(s): scores on so few questions swing a lot between runs.")
    elif total < 50:
        warnings.append(f"Only {total} row(s): fine for a trial run, small for real fine-tuning.")
    if request.validation_fraction > 0 and not splits.rows["validation"]:
        warnings.append("The validation split is empty, so no validation loss will be reported.")
    long_rows = sum(s.get("rows_over_2048_tokens", 0) for s in stats.values())
    if long_rows:
        warnings.append(
            f"{long_rows} row(s) are longer than ~2048 tokens; trainers truncate them unless you raise "
            "the maximum sequence length (mlx_lm.lora: --max-seq-length)."
        )

    report = {
        "name": request.name,
        "format": request.format,
        "format_label": FORMAT_LABELS[request.format],
        "target": request.target,
        "target_label": TARGET_LABELS[request.target],
        "split_level": splits.level,
        "split_files": {s: names[s] for s, rows in splits.rows.items() if rows},
        "stats": stats,
        "warnings": warnings,
        "features": {k: str(v) for k, v in features.items()},
        "datasets_version": datasets.__version__,
        **context,
    }
    (folder / "dataset_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (folder / "README.md").write_text(render_readme(request, report), encoding="utf-8")
    written += [Path("dataset_report.json"), Path("README.md")]
    return BuildOutput(written, stats, warnings, samples)


def zip_folder(folder: Path, files: list[Path], zip_path: Path, top: str) -> None:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for rel in files:
            archive.write(folder / rel, f"{top}/{rel.as_posix()}")


# --------------------------------------------------------------------------- #
# README per trainer
# --------------------------------------------------------------------------- #

def _split_table(report: dict[str, Any]) -> str:
    lines = ["| Split | File | Rows | Documents | ~Tokens |", "|---|---|---:|---:|---:|"]
    for split, stem in report["split_files"].items():
        s = report["stats"][split]
        path = f"data/{stem}.parquet" if report["target"] == "hf" else f"{stem}.jsonl"
        lines.append(f"| {split} | `{path}` | {s['rows']} | {s['documents']} | {s['est_tokens']:,} |")
    return "\n".join(lines)


def render_readme(request: DatasetRequest, report: dict[str, Any]) -> str:
    sft = request.format in SFT_FORMATS
    warnings = "".join(f"- {w}\n" for w in report["warnings"]) or "- None\n"
    head = f"""# {request.name}

Built by CorpusForge from project "{report.get('project_name', '')}".

- **Format:** {report['format_label']}
- **For:** {report['target_label']}
- **Source:** {report.get('source_label', request.source)}
- **Split:** by {report['split_level']} (seed {request.seed})

{_split_table(report)}

Token counts are estimates (~{CHARS_PER_TOKEN} characters per token); the real count depends on the model's tokenizer.

**Warnings**

{warnings}
`provenance/<split>.jsonl` maps each line of a training file to the document, source file and chunk it came from. Rows made from approved synthetic pairs also carry `synthetic_pair_id`.
`dataset_report.json` has the full build configuration and statistics.
"""
    if request.target == "mlx":
        mask = " \\\n    --mask-prompt" if sft else ""
        body = f"""
## Train on an Apple Silicon Mac with MLX LM

```bash
pip install mlx-lm

# LoRA fine-tuning. A 4-bit (quantized) base model uses QLoRA and much less memory.
mlx_lm.lora \\
    --model <base model: Hugging Face id or local path> \\
    --train \\
    --data . \\
    --iters 600{mask}

# Low on memory? Add: --batch-size 1 --num-layers 4 --grad-checkpoint

# Test-set perplexity (if test.jsonl exists)
mlx_lm.lora --model <base model> --adapter-path adapters --data . --test

# Try it
mlx_lm.generate --model <base model> --adapter-path adapters --prompt "..."

# Merge the adapter into the model (optionally --export-gguf for Llama/Mistral-style models)
mlx_lm.fuse --model <base model> --adapter-path adapters
```

Run these from this folder: `--data .` reads `train.jsonl` and, if present, `valid.jsonl` and `test.jsonl`.
{"`--mask-prompt` trains only on the final answer of each row, not the prompt." if sft else "Each line is a `text` record (continued pre-training); `--mask-prompt` does not apply to text data."}
{_chat_note(request)}"""
    elif request.target == "hf" and request.format in DPO_FORMATS:
        files = ", ".join(f'"{s}": "data/{stem}.parquet"' for s, stem in report["split_files"].items())
        shape = ("strings" if request.format == "dpo_standard"
                 else "lists of `{role, content}` messages (`chosen`/`rejected` hold the assistant reply)")
        body = f"""
## Preference data for DPO

Each row has an explicit `prompt`, a `chosen` (preferred) and a `rejected` response, as {shape}.
This is TRL's preference format, read by `DPOTrainer` (and by Unsloth, which builds on TRL).
Every pair comes from a real preference: a preference dataset you imported, or a reviewer's correction
of a model answer in CorpusForge (the correction is `chosen`, the model's original `rejected`).

```python
# A sketch: check the TRL / Unsloth docs for the version you install.
from datasets import load_dataset
from trl import DPOConfig, DPOTrainer

ds = load_dataset("parquet", data_files={{{files}}})
trainer = DPOTrainer(
    model="<your SFT model>",          # DPO usually starts from an instruction-tuned model
    args=DPOConfig(output_dir="dpo-out", beta=0.1),
    train_dataset=ds["train"],
    eval_dataset=ds.get("validation"),
)
trainer.train()
```

DPO needs an NVIDIA GPU (local, Colab, Kaggle or rented); MLX LM has no DPO trainer.
"""
    elif request.target == "hf" and request.format in EVAL_FORMATS:
        held = report.get("held_out", {})
        body = f"""
## Evaluation set

`data/test.jsonl` (and `.parquet`) hold one item per line: `id`, `input` (the question or conversation) and
`expected_output` (the reference answer). Run your model on each `input` and compare its answer with
`expected_output`: exact match for short facts, or a rubric / an LLM judge for longer answers.

```python
from datasets import load_dataset
items = load_dataset("parquet", data_files={{"test": "data/test.parquet"}})["test"]
for item in items:
    answer = generate(item["input"])          # your model
    score(answer, item["expected_output"])    # your metric
```

**Held out from training.** CorpusForge leaves these {len(held.get("document_ids", []))} source document(s) and
{len(held.get("pair_ids", []))} synthetic pair(s) out of this project's later training builds (unless a build turns
that off), so the model is never evaluated on material it trained on. Datasets built *before* this set are not
changed: rebuild them if they should exclude it.
"""
    elif request.target == "hf":
        column = {"cpt_text": "text", "sft_messages": "messages", "sft_prompt_completion": "prompt/completion",
                  "sft_alpaca": "instruction/input/output"}[request.format]
        alpaca = ("\nAlpaca rows are not read by TRL directly: map them to `messages` or `prompt`/`completion` "
                  "with a template first, or rebuild this dataset in one of those formats.\n"
                  if request.format == "sft_alpaca" else "")
        files = ", ".join(f'"{s}": "data/{stem}.parquet"' for s, stem in report["split_files"].items())
        body = f"""
## Load with Hugging Face Datasets

```python
from datasets import load_dataset
ds = load_dataset("parquet", data_files={{{files}}})
```

The same data is also in `data/*.jsonl`.

## Train with TRL or Unsloth (NVIDIA GPU: local, Colab, Kaggle or rented)

The columns are `{column}`. TRL's `SFTTrainer` reads `text`, `messages` and `prompt`/`completion`
datasets directly; Unsloth builds on TRL and publishes ready-made notebooks.
{alpaca}{_chat_note(request)}"""
    else:
        body = """
## Fine-tune with a managed API

`train.jsonl` (and `validation.jsonl`, if present) are chat-format JSONL: one `{"messages": [...]}` object per
line. Upload them with your provider's fine-tuning API or console. Check the provider's limits (minimum number
of examples, maximum tokens per example) before uploading.
"""
    return head + body


def _chat_note(request: DatasetRequest) -> str:
    if request.format != "sft_messages":
        return ""
    note = ("\nChat rows are turned into tokens with the base model's chat template, so use a model that has one "
            "(usually an \"Instruct\" or \"Chat\" model).")
    if request.system_prompt:
        note += (" These rows start with a system message; if the model's template rejects the system role, "
                 "rebuild the dataset without a system prompt.")
    return note + "\n"
