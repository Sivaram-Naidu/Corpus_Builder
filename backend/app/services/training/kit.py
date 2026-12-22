"""Build a training kit for a dataset: plan the settings from the dataset's
statistics, then write the trainer config, scripts, README and data into a zip.

* MLX LM (Apple Silicon): `lora_config.yaml` in mlx-lm's own config format
  (keys checked against mlx-lm 0.32.2's CONFIG_DEFAULTS), `train.sh`,
  `export.sh` (fuse + GGUF + Ollama) and, with an evaluation set, `evaluate.sh`.
* Unsloth / TRL (NVIDIA): `train.py` (Unsloth when available, else plain
  TRL + PEFT, which also runs on an Apple GPU or CPU), `kit_config.json`,
  requirements files and a Colab notebook.

Settings and model ids only ever appear as validated values in JSON/YAML or
the scripts; no user text is executed.
"""

from __future__ import annotations

import json
import math
import shutil
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from app.core.exceptions import ValidationFailed
from app.models import DatasetExport
from app.schemas.dataset import DPO_FORMATS, EVAL_FORMATS
from app.schemas.training import TrainingKitRequest, TrainingPlan
from app.services.datasets.building import CHARS_PER_TOKEN, SPLIT_FILES
from app.services.storage import StorageBackend
from app.services.training.presets import (
    MLX_LM_VERSION, default_model, find_preset, guess_family, mlx_tier,
)

TEMPLATES = Path(__file__).resolve().parent / "templates"
TRAINER_LABELS = {"mlx": "MLX LM on an Apple Silicon Mac", "unsloth": "Unsloth / TRL on an NVIDIA GPU"}
KIND_LABELS = {"cpt": "continued pre-training", "sft": "instruction tuning (SFT)", "dpo": "preference tuning (DPO)"}
LLAMA_CPP_REF = "v1.2.0"  # llama.cpp release used for GGUF conversion
GGUF_NATIVE = ("llama", "mistral")  # mlx_lm.fuse --export-gguf supports only these


@dataclass
class Plan:
    trainer: str
    kind: str
    model_id: str
    family: str
    hf_model: str | None
    settings: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    eval_ds: DatasetExport | None = None


def _kind(fmt: str) -> str:
    return "cpt" if fmt == "cpt_text" else "dpo" if fmt in DPO_FORMATS else "sft"


def _rows(ds: DatasetExport, split: str) -> int:
    return int((ds.splits or {}).get(split, {}).get("rows", 0))


def plan(db: Session, ds: DatasetExport, req: TrainingKitRequest) -> Plan:
    if ds.format in EVAL_FORMATS:
        raise ValidationFailed("This is an evaluation set: it is used to score a model, not to train one. "
                               "Pick it as the evaluation set of a training kit instead.")
    if ds.target == "openai":
        raise ValidationFailed("Managed fine-tuning APIs train in the provider's cloud: upload train.jsonl there. "
                               "For a training kit, rebuild the dataset for MLX LM or Hugging Face / Unsloth.")
    trainer = req.trainer or ("mlx" if ds.target == "mlx" else "unsloth")
    if trainer == "mlx" and ds.target != "mlx":
        raise ValidationFailed("MLX LM needs a dataset built for 'MLX LM (Apple Silicon Mac)'. Rebuild it with that "
                               "target (preference/DPO data cannot be trained with MLX LM).")
    if trainer == "unsloth" and ds.target != "hf":
        raise ValidationFailed("Unsloth / TRL needs a dataset built for 'Hugging Face / Unsloth / TRL'. "
                               "Rebuild it with that target.")
    if ds.format == "sft_alpaca":
        raise ValidationFailed("TRL does not read Alpaca rows directly. Rebuild the dataset as chat messages or "
                               "prompt / completion.")
    kind = _kind(ds.format)
    train_rows, valid_rows, test_rows = _rows(ds, "train"), _rows(ds, "validation"), _rows(ds, "test")
    if train_rows < 1:
        raise ValidationFailed("The dataset has no training rows.")

    preset = find_preset(trainer, req.base_model) if req.base_model else default_model(trainer, req.memory_gb)
    model_id = req.base_model or preset.id  # type: ignore[union-attr]
    family = preset.family if preset else guess_family(model_id)
    warnings: list[str] = []
    if preset and preset.min_memory_gb > req.memory_gb:
        warnings.append(f"{preset.label} needs about {preset.min_memory_gb} GB; with {req.memory_gb} GB it may run "
                        "out of memory. Pick a smaller model or lower the sequence length.")
    if not preset:
        warnings.append(f"{model_id} is not one of the tested presets: check it exists, fits in {req.memory_gb} GB "
                        "and (for MLX) is in MLX format, ideally 4-bit.")
    if preset and preset.license.startswith(("llama", "gemma")):
        warnings.append(f"{preset.label} is under the {preset.license} license: check its terms before you share "
                        "or sell the fine-tuned model.")
    if kind == "cpt" and "instruct" in model_id.lower():
        warnings.append("Continued pre-training usually starts from a base (non-instruct) model; an instruct model "
                        "may lose some of its chat behaviour.")

    # Sequence length from the dataset's real row lengths (95th percentile), rounded up.
    stats = [s for s in (ds.splits or {}).values() if s.get("rows")]
    p95 = max((s.get("p95_chars", 0) for s in stats), default=0) / CHARS_PER_TOKEN
    longest = max((s.get("max_chars", 0) for s in stats), default=0) / CHARS_PER_TOKEN
    if kind == "dpo":  # a row holds the prompt plus two answers; one sequence is the prompt plus one answer
        p95, longest = p95 * 0.67, longest * 0.67
    seq = req.max_seq_length or int(min(4096, max(512, math.ceil(p95 * 1.1 / 256) * 256)))
    if longest > seq:
        warnings.append(f"The longest row is about {int(longest):,} tokens; rows longer than {seq:,} tokens are "
                        "truncated. Raise the maximum sequence length if they matter (needs more memory).")
    if train_rows < 50:
        warnings.append(f"Only {train_rows} training row(s): enough to try the pipeline, too few for a useful model.")
    if not valid_rows:
        warnings.append("No validation split: training runs, but reports no validation loss. Rebuild with a "
                        "validation % to watch for overfitting.")

    epochs = req.epochs or {"cpt": 1.0, "sft": 2.0, "dpo": 1.0}[kind]
    settings: dict[str, Any] = {"epochs": epochs, "max_seq_length": seq, "train_rows": train_rows,
                                "validation_rows": valid_rows, "test_rows": test_rows}
    if trainer == "mlx":
        tier = mlx_tier(req.memory_gb)
        smallest = min(n for n in (train_rows, valid_rows or train_rows, test_rows or train_rows))
        batch = max(1, min(int(tier["batch_size"]), smallest))  # mlx-lm needs >= batch_size rows in every split
        iters = max(10, math.ceil(train_rows * epochs / batch))
        settings.update(
            batch_size=batch, grad_accum=tier["grad_accum"], num_layers=tier["num_layers"],
            grad_checkpoint=tier["grad_checkpoint"], iters=iters,
            learning_rate=req.learning_rate or 1e-5, lora_rank=req.lora_rank or 8, lora_scale=20.0,
            steps_per_eval=max(10, iters // 5), save_every=max(10, iters // 5),
            steps_per_report=max(1, min(10, iters // 10)), mask_prompt=kind == "sft",
        )
        if req.memory_gb <= 16:
            warnings.append(f"Settings for {req.memory_gb} GB: batch {batch}, {tier['num_layers']} LoRA layers, "
                            "gradient checkpointing. Close other apps while training.")
    else:
        batch = 1 if req.memory_gb < 16 else 2
        steps = max(1, math.ceil(train_rows * epochs / (batch * 4)))
        settings.update(
            batch_size=batch, grad_accum=4, learning_rate=req.learning_rate or {"cpt": 5e-5, "sft": 2e-4, "dpo": 5e-6}[kind],
            lora_rank=req.lora_rank or 16, lora_alpha=req.lora_rank or 16, beta=0.1 if kind == "dpo" else None,
            load_in_4bit="bnb-4bit" in model_id, approx_steps=steps, logging_steps=max(1, min(10, steps // 10)),
        )

    eval_ds = None
    if req.eval_dataset_id:
        eval_ds = db.get(DatasetExport, req.eval_dataset_id)
        if eval_ds is None or eval_ds.project_id != ds.project_id or eval_ds.format not in EVAL_FORMATS:
            raise ValidationFailed("The evaluation set must be an evaluation dataset of the same project.")
        # Scores mean nothing if the model trained on the evaluation items: training builds leave
        # them out only when built after the evaluation set, with "exclude held-out" on.
        if ds.created_at < eval_ds.created_at:
            warnings.append(f"This dataset was built before the evaluation set '{eval_ds.name}', so it may contain "
                            "its items and scores would look better than they are. Rebuild the dataset first.")
        elif not (ds.config or {}).get("exclude_held_out", True):
            warnings.append(f"This dataset was built with evaluation items included, so it may overlap "
                            f"'{eval_ds.name}'. Rebuild it with 'Leave out evaluation items' on.")
    return Plan(trainer, kind, model_id, family, preset.hf_model if preset else None, settings, warnings, eval_ds)


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #

def _yaml_value(value: Any) -> str:
    return json.dumps(value)  # JSON scalars are valid YAML


def mlx_config(p: Plan) -> str:
    s = p.settings
    lines = [
        "# MLX LM LoRA config, generated by CorpusForge for mlx-lm " + MLX_LM_VERSION + ".",
        "# Run: ./train.sh   (or: mlx_lm.lora --config lora_config.yaml). Command-line flags override these values.",
        f"model: {_yaml_value(p.model_id)}",
        "train: true",
        "fine_tune_type: lora   # a 4-bit model trains as QLoRA automatically",
        "optimizer: adamw",
        'data: "data"           # train.jsonl, valid.jsonl, test.jsonl',
        "seed: 0",
        f"num_layers: {s['num_layers']}        # LoRA on the last N transformer blocks (-1 = all)",
        f"batch_size: {s['batch_size']}",
        f"grad_accumulation_steps: {s['grad_accum']}",
        f"iters: {s['iters']}            # ~{s['epochs']:g} epoch(s) over {s['train_rows']:,} training rows",
        "val_batches: -1        # the whole validation set",
        f"learning_rate: {s['learning_rate']:.1e}",  # 1.0e-05: a float to every YAML parser (1e-05 is a string to PyYAML)
        f"steps_per_report: {s['steps_per_report']}",
        f"steps_per_eval: {s['steps_per_eval']}",
        f"save_every: {s['save_every']}",
        'adapter_path: "adapters"',
        "test: false            # ./train.sh --test --adapter-path adapters gives test-set perplexity",
        "test_batches: -1",
        f"max_seq_length: {s['max_seq_length']}",
        f"grad_checkpoint: {_yaml_value(s['grad_checkpoint'])}",
        f"mask_prompt: {_yaml_value(s['mask_prompt'])}   # train only on the answer (chat / completion data)",
        "lora_parameters:",
        f"  rank: {s['lora_rank']}",
        f"  scale: {float(s['lora_scale'])}",
        "  dropout: 0.0",
        "",
    ]
    return "\n".join(lines)


def kit_config(p: Plan, ds: DatasetExport, req: TrainingKitRequest) -> dict[str, Any]:
    s = p.settings
    return {
        "generated_by": "CorpusForge",
        "dataset": ds.name,
        "dataset_format": ds.format,
        "kind": p.kind,
        "trainer": p.trainer,
        "base_model": p.model_id,
        "hf_model": p.hf_model,
        "model_family": p.family,
        "model_name": req.model_name,
        "split_files": {split: stem for split, stem in SPLIT_FILES[ds.target].items() if _rows(ds, split)},
        "train_rows": s["train_rows"],
        "epochs": s["epochs"],
        "learning_rate": s["learning_rate"],
        "batch_size": s["batch_size"],
        "grad_accum": s["grad_accum"],
        "max_seq_length": s["max_seq_length"],
        "lora_rank": s["lora_rank"],
        "lora_alpha": s.get("lora_alpha", s["lora_rank"]),
        "load_in_4bit": s.get("load_in_4bit", False),
        "beta": s.get("beta"),
        "logging_steps": s.get("logging_steps", s.get("steps_per_report", 10)),
        "seed": 3407,
        "export_gguf": req.export_gguf,
    }


_MLX_SETUP = f"""cd "$(dirname "$0")"
if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
  echo "MLX LM needs an Apple Silicon Mac (M1 or newer)." >&2; exit 1
fi
# make_env DIR PACKAGES...: a Python 3.11+ environment in DIR with PACKAGES installed.
make_env() {{
  local dir="$1"; shift
  if [ ! -x "$dir/bin/python" ]; then
    if command -v uv >/dev/null 2>&1; then
      uv venv "$dir" --python 3.12
    else
      PY="$(command -v python3.12 || command -v python3.13 || command -v python3.11 || true)"
      [ -n "$PY" ] || {{ echo "Install Python 3.11+ or uv first: brew install uv" >&2; exit 1; }}
      "$PY" -m venv "$dir"
    fi
  fi
  if command -v uv >/dev/null 2>&1; then uv pip install --python "$dir/bin/python" "$@"; else "$dir/bin/python" -m pip install "$@"; fi
}}
# Installed again whenever missing, so an interrupted first install is repaired on the next run.
[ -x .venv/bin/mlx_lm.lora ] || make_env .venv "mlx-lm[train]=={MLX_LM_VERSION}"
"""


def mlx_scripts(p: Plan, req: TrainingKitRequest) -> dict[str, str]:
    header = "#!/usr/bin/env bash\n# Generated by CorpusForge.\nset -euo pipefail\n"
    files = {
        "train.sh": header + "# Fine-tune with MLX LM. Extra flags are passed on, e.g. ./train.sh --iters 20\n"
        + _MLX_SETUP + ".venv/bin/mlx_lm.lora --config lora_config.yaml \"$@\"\n",
    }
    model, name = p.model_id, req.model_name
    if p.family in GGUF_NATIVE:
        convert = (f'.venv/bin/mlx_lm.fuse --model "{model}" --adapter-path adapters --save-path fused_model '
                   "--dequantize --export-gguf --gguf-path model-f16.gguf\n"
                   "GGUF=fused_model/model-f16.gguf\n")
    else:  # mlx-lm exports GGUF only for Llama/Mistral; llama.cpp's converter handles the rest
        # The converter pins an older transformers than mlx-lm needs, so it gets its own environment,
        # and llama.cpp is pinned to a release. The base model's own tokenizer files replace the ones
        # re-saved by fuse, so the converter's transformers version can read them.
        convert = (f'.venv/bin/mlx_lm.fuse --model "{model}" --adapter-path adapters --save-path fused_model --dequantize\n'
                   f"[ -d llama.cpp ] || git clone --depth 1 --branch {LLAMA_CPP_REF} https://github.com/ggml-org/llama.cpp\n"
                   "[ -x .convert-venv/bin/python ] && .convert-venv/bin/python -c 'import gguf, transformers, torch' 2>/dev/null \\\n"
                   "  || make_env .convert-venv -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt\n"
                   f'.venv/bin/python - "{model}" <<\'PY\'\n'
                   "import shutil, sys\nfrom pathlib import Path\nfrom huggingface_hub import snapshot_download\n"
                   "src = Path(snapshot_download(sys.argv[1], allow_patterns=[\"tokenizer*\", \"special_tokens_map.json\", "
                   "\"vocab.json\", \"merges.txt\", \"added_tokens.json\", \"chat_template.jinja\"]))\n"
                   "for f in src.iterdir():\n    if f.is_file():\n        shutil.copy(f, Path(\"fused_model\") / f.name)\nPY\n"
                   ".convert-venv/bin/python llama.cpp/convert_hf_to_gguf.py fused_model --outfile model-f16.gguf --outtype f16\n"
                   "GGUF=model-f16.gguf\n")
    files["export.sh"] = (header + "# Merge the LoRA adapter into the model, convert to GGUF and import into Ollama.\n"
                          + _MLX_SETUP + "[ -d adapters ] || { echo \"Train first: ./train.sh\" >&2; exit 1; }\n"
                          + convert
                          + 'echo "FROM ./$GGUF" > Modelfile\n'
                          + "if command -v ollama >/dev/null 2>&1; then\n"
                          + f"  ollama create {name} -f Modelfile --quantize q4_K_M\n"
                          + f'  echo "Run it: ollama run {name}"\n'
                          + "else\n"
                          + f'  echo "Install Ollama (brew install ollama), then: ollama create {name} -f Modelfile --quantize q4_K_M"\n'
                          + "fi\n")
    if p.eval_ds is not None:
        files["evaluate.sh"] = (header + "# Score the base model and the fine-tuned one on eval/test.jsonl.\n"
                                + _MLX_SETUP
                                + f'.venv/bin/python evaluate.py --backend mlx --model "{model}" --label base "$@"\n'
                                + f'.venv/bin/python evaluate.py --backend mlx --model "{model}" --adapter adapters --label tuned "$@"\n')
    return files


def colab_notebook(p: Plan, top: str) -> str:
    def md(text: str) -> dict[str, Any]:
        return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}

    def code(text: str) -> dict[str, Any]:
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                "source": text.splitlines(keepends=True)}

    cells = [
        md(f"# Fine-tune {p.model_id} on Colab with Unsloth\n\nGenerated by CorpusForge for {KIND_LABELS[p.kind]}.\n\n"
           "1. **Runtime → Change runtime type → T4 GPU** (free) or better.\n"
           f"2. Run the cells in order. The upload cell asks for **{top}.zip** (this kit).\n"),
        code("!nvidia-smi"),
        code("%pip install -q unsloth"),
        code("import glob, os, zipfile\n"
             "if not glob.glob('*/kit_config.json'):\n"
             "    from google.colab import files\n"
             "    for name in files.upload():   # choose the kit .zip\n"
             "        zipfile.ZipFile(name).extractall('.')\n"
             "kit = os.path.dirname(glob.glob('*/kit_config.json')[0])\n"
             "os.chdir(kit)\n"
             "print('Kit folder:', kit)"),
        md("Optional: a 5-step smoke test catches problems before the full run."),
        code("!python train.py --max-steps 5 --no-export"),
        code("!python train.py"),
    ]
    if p.eval_ds is not None:
        cells.append(code(f"!python evaluate.py --backend hf --model {p.model_id} --label base --limit 50\n"
                          f"!python evaluate.py --backend hf --model {p.model_id} --adapter outputs/adapter --label tuned --limit 50"))
    cells += [
        md("Download the results (adapter, GGUF if the export succeeded, Modelfile)."),
        code("import shutil\nfrom google.colab import files\n"
             "shutil.make_archive('trained', 'zip', '.', 'outputs')\nfiles.download('trained.zip')"),
    ]
    notebook = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                             "kernelspec": {"name": "python3", "display_name": "Python 3"}},
                "nbformat": 4, "nbformat_minor": 5}
    return json.dumps(notebook, indent=1)


REQUIREMENTS_UNSLOTH = "# NVIDIA GPU (Linux, Windows or Colab). Unsloth pins compatible TRL / Transformers versions.\nunsloth\n"
REQUIREMENTS_HF = """# Plain Hugging Face route (python train.py --backend hf): NVIDIA, Apple GPU (MPS) or CPU.
# Versions bounded to what Unsloth 2026.12 supports and CorpusForge tested.
torch
transformers>=4.56.2,<=5.18.0
trl>=1.0,<=1.20.0
peft>=0.18.0
datasets>=4.7.0,<5
accelerate
"""


def render_readme(p: Plan, ds: DatasetExport, req: TrainingKitRequest, top: str) -> str:
    s = p.settings
    warn = "".join(f"- {w}\n" for w in p.warnings) or "- None\n"
    rows = "\n".join(f"| {k.replace('_', ' ')} | {v} |" for k, v in s.items() if v is not None)
    head = f"""# Training kit: {ds.name}

Generated by CorpusForge: **{KIND_LABELS[p.kind]}** of **{p.model_id}** with **{TRAINER_LABELS[p.trainer]}**.
The settings below were planned from this dataset's statistics; change them in
{"`lora_config.yaml`" if p.trainer == "mlx" else "`kit_config.json` or with `train.py` flags"}.

| Setting | Value |
|---|---|
{rows}

**Warnings**

{warn}
The `data/` folder is the dataset exactly as CorpusForge exported it (`provenance/` maps each row to its source).
"""
    if p.trainer == "mlx":
        evaluation = ("""
## 3. Evaluate

```bash
./evaluate.sh                 # base model vs. fine-tuned on eval/test.jsonl -> results/
./evaluate.sh --limit 20      # quicker
```

Scores: exact match, "contains the reference" and token F1. Read `results/*.jsonl` for long answers.
""" if p.eval_ds is not None else "")
        gguf_note = ("mlx-lm exports GGUF itself for Llama/Mistral models." if p.family in GGUF_NATIVE else
                     "mlx-lm exports GGUF only for Llama/Mistral models, so `export.sh` uses llama.cpp's converter "
                     "(it clones llama.cpp, about 100 MB).")
        body = f"""
## 1. Set up and train (Apple Silicon Mac, macOS 14+)

```bash
cd {top}
chmod +x *.sh
./train.sh                    # creates .venv, installs mlx-lm {MLX_LM_VERSION}, trains -> adapters/
./train.sh --iters 10         # quick smoke test first (flags override lora_config.yaml)
```

The first run downloads the base model from Hugging Face. Training prints the training and validation loss; the
validation loss should fall and then flatten. If it rises while the training loss keeps falling, the model is
overfitting: stop earlier (lower `iters`).

**Out of memory?** In `lora_config.yaml`: lower `batch_size` (raise `grad_accumulation_steps` to compensate),
lower `num_layers` (8 or 4), set `grad_checkpoint: true`, lower `max_seq_length`, or pick a smaller model.

## 2. Try it

```bash
.venv/bin/mlx_lm.generate --model {p.model_id} --adapter-path adapters --prompt "..."
.venv/bin/mlx_lm.lora --model {p.model_id} --adapter-path adapters --data data --test   # test-set perplexity
```
{evaluation}
## {4 if p.eval_ds is not None else 3}. Export to Ollama

```bash
./export.sh                   # fuse adapter -> GGUF -> ollama create {req.model_name}
ollama run {req.model_name}
```

{gguf_note} Ollama quantizes the GGUF to q4_K_M while importing.
"""
    else:
        evaluation = (f"""
## Evaluate

```bash
python evaluate.py --backend hf --model {p.model_id} --label base
python evaluate.py --backend hf --model {p.model_id} --adapter outputs/adapter --label tuned
```
""" if p.eval_ds is not None else "")
        body = f"""
## Option A: Google Colab or Kaggle (free NVIDIA T4)

Open `colab.ipynb` in Colab, choose a T4 GPU runtime, run the cells and upload this kit's zip when asked.

## Option B: your own NVIDIA GPU

```bash
cd {top}
uv venv .venv --python 3.12 && source .venv/bin/activate     # or python -m venv .venv
uv pip install -r requirements.txt                           # Unsloth (pulls TRL, Transformers, PEFT)
python train.py --max-steps 5 --no-export                    # smoke test
python train.py                                              # full run -> outputs/
```

## Option C: no NVIDIA GPU (Apple GPU or CPU, slow)

```bash
uv pip install -r requirements-hf.txt
python train.py --backend hf --max-steps 5     # uses {p.hf_model or 'a full-precision model'}
```

Unsloth's 4-bit checkpoints only load on NVIDIA, so this route uses the full-precision model. On a Mac,
MLX LM is faster: rebuild the dataset for MLX LM and download an MLX kit instead (not for DPO).

**Out of memory?** `python train.py --batch-size 1 --grad-accum 8 --max-seq-length 1024`, or a smaller model
(`--model ...`).
{evaluation}
## Export

With Unsloth, `train.py` writes a q4_K_M GGUF to `outputs/gguf/` and a `Modelfile`:
`ollama create {req.model_name} -f Modelfile && ollama run {req.model_name}`.
If the GGUF step fails (it compiles llama.cpp), the adapter in `outputs/adapter` is still saved. With
`--backend hf`, the merged model is saved to `outputs/merged`; convert it with llama.cpp in a separate
environment (its converter pins an older `transformers` than training needs):
`git clone --depth 1 --branch {LLAMA_CPP_REF} https://github.com/ggml-org/llama.cpp`, `python -m venv convert-env && convert-env/bin/pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt`, then
`convert-env/bin/python llama.cpp/convert_hf_to_gguf.py outputs/merged --outfile model-f16.gguf --outtype f16`.
"""
    return head + body


# --------------------------------------------------------------------------- #
# Kit assembly
# --------------------------------------------------------------------------- #

def to_plan_out(p: Plan, ds: DatasetExport, req: TrainingKitRequest) -> TrainingPlan:
    if p.trainer == "mlx":
        commands = ["chmod +x *.sh", "./train.sh --iters 10   # smoke test", "./train.sh"]
        if p.eval_ds is not None:
            commands.append("./evaluate.sh")
        commands += ["./export.sh", f"ollama run {req.model_name}"]
        files = ["README.md", "lora_config.yaml", "train.sh", "export.sh", "kit_config.json", "data/"]
        preview = mlx_config(p)
    else:
        commands = ["Colab: open colab.ipynb, T4 GPU runtime, run all cells", "uv pip install -r requirements.txt",
                    "python train.py --max-steps 5 --no-export   # smoke test", "python train.py"]
        files = ["README.md", "train.py", "kit_config.json", "requirements.txt", "requirements-hf.txt",
                 "colab.ipynb", "data/"]
        preview = json.dumps(kit_config(p, ds, req), indent=2)
    if p.eval_ds is not None:
        files += ["evaluate.py", "eval/test.jsonl"] + (["evaluate.sh"] if p.trainer == "mlx" else [])
    return TrainingPlan(
        trainer=p.trainer, trainer_label=TRAINER_LABELS[p.trainer], kind=p.kind,  # type: ignore[arg-type]
        base_model=p.model_id, model_family=p.family, settings=p.settings, commands=commands, files=files,
        warnings=p.warnings, config_preview=preview,
    )


def _copy_dataset(storage: StorageBackend, ds: DatasetExport, dest: Path) -> list[Path]:
    """The dataset's export files: data files under data/, provenance kept, its README renamed."""
    written = []
    for rel in (ds.report or {}).get("files", []):
        rel_path = Path(rel)
        if rel_path.name == "README.md":
            target = Path("data") / "DATASET_README.md"
        elif rel_path.parts[0] in ("data", "provenance"):
            target = rel_path
        else:
            target = Path("data") / rel_path.name
        (dest / target).parent.mkdir(parents=True, exist_ok=True)
        with storage.local_path(ds.storage_prefix + rel) as src:
            shutil.copyfile(src, dest / target)
        written.append(target)
    return written


def build_kit(db: Session, storage: StorageBackend, ds: DatasetExport, req: TrainingKitRequest,
              work: Path) -> tuple[Path, str]:
    """Write the kit into `work` and zip it. Returns (zip path, download file name)."""
    p = plan(db, ds, req)
    slug = (ds.report or {}).get("zip_name", "dataset.zip").removesuffix(".zip")
    top = f"{slug}-{'mlx' if p.trainer == 'mlx' else 'unsloth'}-kit"
    folder = work / top
    folder.mkdir(parents=True)
    files = _copy_dataset(storage, ds, folder)

    def put(rel: str, text: str) -> None:
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        (folder / rel).write_text(text, encoding="utf-8", newline="\n")
        files.append(Path(rel))

    put("kit_config.json", json.dumps(kit_config(p, ds, req), indent=2))
    put("README.md", render_readme(p, ds, req, top))
    if p.trainer == "mlx":
        put("lora_config.yaml", mlx_config(p))
        for name, text in mlx_scripts(p, req).items():
            put(name, text)
    else:
        put("train.py", (TEMPLATES / "train.py").read_text(encoding="utf-8"))
        put("requirements.txt", REQUIREMENTS_UNSLOTH)
        put("requirements-hf.txt", REQUIREMENTS_HF)
        put("colab.ipynb", colab_notebook(p, top))
    if p.eval_ds is not None:
        put("evaluate.py", (TEMPLATES / "evaluate.py").read_text(encoding="utf-8"))
        eval_files = (p.eval_ds.report or {}).get("files", [])
        src = next((f for f in eval_files if f.endswith("test.jsonl") and not f.startswith("provenance")), None)
        if src is None:
            raise ValidationFailed("The evaluation set has no test.jsonl file.")
        (folder / "eval").mkdir(exist_ok=True)
        with storage.local_path(p.eval_ds.storage_prefix + src) as path:
            shutil.copyfile(path, folder / "eval" / "test.jsonl")
        files.append(Path("eval/test.jsonl"))

    zip_path = work / f"{top}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for rel in files:
            info = zipfile.ZipInfo.from_file(folder / rel, f"{top}/{rel.as_posix()}")
            if rel.suffix in (".sh", ".py"):
                info.external_attr = (0o100755 << 16)  # executable when unzipped on macOS / Linux
            with (folder / rel).open("rb") as fh:
                archive.writestr(info, fh.read(), compress_type=zipfile.ZIP_DEFLATED)
    return zip_path, f"{top}.zip"
