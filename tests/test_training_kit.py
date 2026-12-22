"""Phase 7: training kits (MLX LM, Unsloth / TRL) and the DataTrove (Phase 6) size suggestion."""

from __future__ import annotations

import importlib.util
import io
import json
import py_compile
import zipfile
from pathlib import Path
from typing import Any

import yaml

TEMPLATES = Path(__file__).resolve().parents[1] / "backend" / "app" / "services" / "training" / "templates"

# Keys of mlx-lm 0.32.2's CONFIG_DEFAULTS (mlx_lm/lora.py), read from the released source.
MLX_CONFIG_KEYS = {
    "model", "train", "fine_tune_type", "optimizer", "optimizer_config", "data", "seed", "num_layers",
    "batch_size", "iters", "val_batches", "learning_rate", "steps_per_report", "steps_per_eval",
    "resume_adapter_file", "adapter_path", "save_every", "test", "test_batches", "max_seq_length", "config",
    "grad_checkpoint", "grad_accumulation_steps", "clear_cache_threshold", "lr_schedule", "lora_parameters",
    "mask_prompt", "report_to", "project_name", "trust_remote_code",
}

QA_CSV = "question,answer\n" + "".join(
    f"What does AWS service number {i} do?,Service {i} stores and serves data for applications in the cloud.\n"
    for i in range(12))
PREFS = "\n".join(json.dumps({"prompt": f"Explain topic {i}.", "chosen": f"A clear, correct answer about {i}.",
                              "rejected": "I don't know."}) for i in range(8)) + "\n"


def _project(client: Any, files: dict[str, tuple[str, str]]) -> str:
    pid = client.post("/api/projects", json={"name": "P7", "training_objective": "sft"}).json()["id"]
    up = client.post(f"/api/projects/{pid}/upload",
                     files=[("files", (n, b.encode(), m)) for n, (b, m) in files.items()]).json()
    assert len(up["accepted"]) == len(files), up
    assert client.post(f"/api/projects/{pid}/process", json={}).json()["status"] == "completed"
    assert client.post(f"/api/projects/{pid}/curate", json={"engine": "native"}).json()["status"] == "completed"
    return pid


def _dataset(client: Any, pid: str, **body: Any) -> str:
    job = client.post(f"/api/projects/{pid}/datasets", json=body).json()
    assert job["status"] == "completed", job.get("error")
    return job["result"]["dataset_id"]


def _kit(client: Any, ds_id: str, **body: Any) -> tuple[zipfile.ZipFile, str]:
    res = client.post(f"/api/datasets/{ds_id}/training-kit", json=body)
    assert res.status_code == 200, res.text
    archive = zipfile.ZipFile(io.BytesIO(res.content))
    top = archive.namelist()[0].split("/")[0]
    return archive, top


def test_mlx_kit_for_instruction_tuning(client: Any) -> None:
    pid = _project(client, {"qa.csv": (QA_CSV, "text/csv")})
    ds = _dataset(client, pid, name="aws-sft", format="sft_messages", target="mlx", validation_fraction=0.2,
                  test_fraction=0.1)

    plan = client.post(f"/api/datasets/{ds}/training-plan", json={"memory_gb": 16}).json()
    assert plan["trainer"] == "mlx" and plan["kind"] == "sft"
    assert plan["base_model"] == "mlx-community/Qwen3-4B-Instruct-2507-4bit"
    s = plan["settings"]
    assert s["batch_size"] <= min(s["train_rows"], s["validation_rows"], s["test_rows"]), "mlx-lm needs a full batch per split"
    assert s["mask_prompt"] is True and s["iters"] >= 10 and 512 <= s["max_seq_length"] <= 4096
    assert any("too few for a useful model" in w for w in plan["warnings"])

    archive, top = _kit(client, ds, memory_gb=16, model_name="aws-helper")
    names = set(archive.namelist())
    for rel in ("README.md", "lora_config.yaml", "train.sh", "export.sh", "kit_config.json",
                "data/train.jsonl", "data/valid.jsonl", "data/test.jsonl", "data/DATASET_README.md"):
        assert f"{top}/{rel}" in names, rel
    config = yaml.safe_load(archive.read(f"{top}/lora_config.yaml"))
    assert set(config) <= MLX_CONFIG_KEYS, set(config) - MLX_CONFIG_KEYS
    assert config["model"] == plan["base_model"] and config["data"] == "data" and config["mask_prompt"] is True
    assert config["lora_parameters"] == {"rank": 8, "scale": 20.0, "dropout": 0.0}
    assert isinstance(config["learning_rate"], float) and config["learning_rate"] == 1e-5
    train_sh = archive.read(f"{top}/train.sh").decode()
    assert "mlx-lm[train]==0.32.2" in train_sh and "mlx_lm.lora --config lora_config.yaml" in train_sh
    assert archive.getinfo(f"{top}/train.sh").external_attr >> 16 & 0o111, "scripts are executable"
    export = archive.read(f"{top}/export.sh").decode()
    assert "convert_hf_to_gguf.py" in export and "--export-gguf" not in export  # Qwen: llama.cpp converter
    assert "ollama create aws-helper" in export
    assert b"\r\n" not in archive.read(f"{top}/train.sh"), "shell scripts use LF line endings"

    # Llama models use mlx-lm's own GGUF export.
    archive, top = _kit(client, ds, base_model="mlx-community/Llama-3.2-3B-Instruct-4bit")
    export = archive.read(f"{top}/export.sh").decode()
    assert "--export-gguf" in export and "convert_hf_to_gguf" not in export
    assert "llama3.2 license" in archive.read(f"{top}/README.md").decode()

    # Little memory: smaller settings and a warning when the model is too big.
    plan8 = client.post(f"/api/datasets/{ds}/training-plan",
                        json={"memory_gb": 8, "base_model": "mlx-community/Qwen3-8B-4bit"}).json()
    assert plan8["settings"]["num_layers"] == 4 and plan8["settings"]["grad_checkpoint"] is True
    assert any("may run out of memory" in w for w in plan8["warnings"])


def test_unsloth_kit_for_dpo_with_evaluation(client: Any) -> None:
    qa = "question,answer\n" + "".join(f"Eval question {i} about S3?,Reference answer {i} about buckets.\n" for i in range(6))
    pid = _project(client, {"prefs.jsonl": (PREFS, "application/jsonl"), "qa.csv": (qa, "text/csv")})
    ev = _dataset(client, pid, name="eval", format="eval_qa", target="hf")
    dpo = _dataset(client, pid, name="prefs", format="dpo_standard", target="hf", validation_fraction=0.25)

    plan = client.post(f"/api/datasets/{dpo}/training-plan", json={"memory_gb": 16, "eval_dataset_id": ev}).json()
    assert plan["trainer"] == "unsloth" and plan["kind"] == "dpo"
    assert plan["base_model"] == "unsloth/Qwen3-8B-unsloth-bnb-4bit"
    assert plan["settings"]["learning_rate"] == 5e-6 and plan["settings"]["beta"] == 0.1
    assert "evaluate.py" in plan["files"]

    archive, top = _kit(client, dpo, memory_gb=16, eval_dataset_id=ev)
    names = set(archive.namelist())
    for rel in ("train.py", "kit_config.json", "requirements.txt", "requirements-hf.txt", "colab.ipynb",
                "evaluate.py", "eval/test.jsonl", "data/train.parquet", "data/validation.parquet"):
        assert f"{top}/{rel}" in names, rel
    cfg = json.loads(archive.read(f"{top}/kit_config.json"))
    assert cfg["kind"] == "dpo" and cfg["load_in_4bit"] is True and cfg["hf_model"] == "Qwen/Qwen3-8B"
    assert cfg["split_files"]["train"] == "train"
    notebook = json.loads(archive.read(f"{top}/colab.ipynb"))
    assert notebook["nbformat"] == 4 and any("train.py" in "".join(c["source"]) for c in notebook["cells"])
    items = [json.loads(x) for x in archive.read(f"{top}/eval/test.jsonl").decode().splitlines()]
    assert len(items) == 6 and set(items[0]) == {"id", "input", "expected_output"}


def test_kits_refuse_what_cannot_be_trained(client: Any) -> None:
    pid = _project(client, {"qa.csv": (QA_CSV, "text/csv")})
    ev = _dataset(client, pid, name="eval", format="eval_qa", target="hf")
    api = _dataset(client, pid, format="sft_messages", target="openai", exclude_held_out=False)
    alpaca = _dataset(client, pid, format="sft_alpaca", target="hf", exclude_held_out=False)
    hf = _dataset(client, pid, format="sft_messages", target="hf", exclude_held_out=False)
    cases = [
        (ev, {}, "evaluation set"),
        (api, {}, "provider's cloud"),
        (alpaca, {}, "Alpaca"),
        (hf, {"trainer": "mlx"}, "MLX LM needs a dataset built for"),
        (hf, {"base_model": "x/y; rm -rf ~"}, "Hugging Face model id like org/model-name"),
        (hf, {"model_name": "My Model"}, "Ollama model name"),
        (hf, {"eval_dataset_id": hf}, "evaluation dataset of the same project"),
    ]
    for ds, body, expected in cases:
        res = client.post(f"/api/datasets/{ds}/training-plan", json=body)
        assert res.status_code == 422 and expected in res.text, (body, res.text)
    assert client.post("/api/datasets/nope/training-kit", json={}).status_code == 404
    presets = client.get("/api/training/presets").json()
    assert presets["mlx"] and presets["unsloth"] and 16 in presets["memory_options"]


def test_templates_are_valid_python_and_scoring_works(tmp_path: Path) -> None:
    for name in ("train.py", "evaluate.py"):
        py_compile.compile(str(TEMPLATES / name), cfile=str(tmp_path / f"{name}c"), doraise=True)
    spec = importlib.util.spec_from_file_location("kit_evaluate", TEMPLATES / "evaluate.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    assert module.normalize("The  S3 Bucket!") == "s3 bucket"
    assert module.f1("objects in buckets", "Objects are stored in buckets") > 0.5
    assert module.f1("no", "yes") == 0.0
    assert module.strip_thinking("<think>hmm</think> Blue.") == "Blue."


def test_large_projects_get_the_datatrove_suggestion(client: Any, monkeypatch: Any) -> None:
    from app.core.config import get_settings

    pid = _project(client, {"qa.csv": (QA_CSV, "text/csv")})
    small = client.get(f"/api/projects/{pid}/scale").json()
    assert small["documents"] == 12 and not small["suggest_datatrove"] and small["advice"] is None
    assert pid not in [s["project_id"] for s in client.get("/api/stats").json()["scale_suggestions"]]

    settings = get_settings()
    monkeypatch.setattr(settings, "scale_suggest_documents", 20)
    half = client.get(f"/api/projects/{pid}/scale").json()
    assert half["approaching"] and not half["suggest_datatrove"] and "halfway" in half["advice"]

    monkeypatch.setattr(settings, "scale_suggest_documents", 10)
    big = client.get(f"/api/projects/{pid}/scale").json()
    assert big["suggest_datatrove"] and "DataTrove" in big["advice"] and "12 documents" in big["reasons"][0]
    dash = client.get("/api/stats").json()["scale_suggestions"]
    assert pid in [s["project_id"] for s in dash]
    job = client.post(f"/api/projects/{pid}/curate", json={"engine": "native"}).json()
    assert job["status"] == "completed" and "consider DataTrove (Phase 6)" in job["message"]
    assert job["result"]["scale_advice"]
