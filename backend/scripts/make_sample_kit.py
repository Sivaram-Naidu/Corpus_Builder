"""Build sample training kits from built-in sample data, through the real API.

Used by CI to prove a generated kit actually trains (on a Mac with MLX LM, and
with TRL on CPU), and handy for trying a kit without your own data:

    python scripts/make_sample_kit.py --out /tmp/kits --model HuggingFaceTB/SmolLM2-135M-Instruct

It runs the app in-process against a temporary data folder (your projects are
not touched) and writes, unzipped, into --out:
    sft-mlx-kit/   sft-unsloth-kit/   dpo-unsloth-kit/   (each with an evaluation set)
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

QA = "question,answer\n" + "".join(
    f"What does the sample service number {i} store?,Sample service {i} stores objects in buckets.\n"
    for i in range(24))
PREFS = "\n".join(json.dumps({"prompt": f"What does sample service {i} store?",
                              "chosen": f"Sample service {i} stores objects in buckets.",
                              "rejected": "It is a spreadsheet program."}) for i in range(24)) + "\n"
EVAL = "question,answer\n" + "".join(
    f"Which sample service keeps item {i}?,Sample service {i} keeps it in a bucket.\n" for i in range(4))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--mlx-model", default="mlx-community/SmolLM2-135M-Instruct")
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct", help="for the Unsloth/TRL kits")
    args = parser.parse_args()

    os.environ["CORPUSFORGE_DATA_DIR"] = tempfile.mkdtemp(prefix="corpusforge-sample-")
    os.environ["CORPUSFORGE_SYNC_JOBS"] = "1"
    from fastapi.testclient import TestClient

    from app.main import create_app

    def check(res):
        if res.status_code >= 400:
            sys.exit(f"{res.request.method} {res.request.url}: {res.status_code} {res.text}")
        return res.json() if "json" in res.headers.get("content-type", "") else res

    with TestClient(create_app()) as client:
        pid = check(client.post("/api/projects", json={"name": "Sample kits", "training_objective": "sft"}))["id"]
        files = [("files", (name, body.encode(), mime)) for name, body, mime in
                 (("qa.csv", QA, "text/csv"), ("prefs.jsonl", PREFS, "application/jsonl"), ("eval.csv", EVAL, "text/csv"))]
        check(client.post(f"/api/projects/{pid}/upload", files=files))
        check(client.post(f"/api/projects/{pid}/process", json={}))
        check(client.post(f"/api/projects/{pid}/curate", json={"engine": "native"}))

        def dataset(**body):
            job = check(client.post(f"/api/projects/{pid}/datasets", json=body))
            if job["status"] != "completed":
                sys.exit(f"dataset build failed: {job.get('error')}")
            return job["result"]["dataset_id"]

        # Training sets first: an evaluation set holds its rows out of builds made after it. (In this
        # sample it overlaps the training data; with real data, build the evaluation set first.)
        built = {
            "sft-mlx-kit": dataset(name="sample-sft-mlx", format="sft_messages", target="mlx",
                                   validation_fraction=0.2, test_fraction=0.1),
            "sft-unsloth-kit": dataset(name="sample-sft-hf", format="sft_messages", target="hf",
                                       validation_fraction=0.2),
            "dpo-unsloth-kit": dataset(name="sample-dpo", format="dpo_standard", target="hf",
                                       validation_fraction=0.2),
        }
        ev = dataset(name="sample-eval", format="eval_qa", target="hf")
        kits = {name: (ds, args.mlx_model if "mlx" in name else args.model) for name, ds in built.items()}
        args.out.mkdir(parents=True, exist_ok=True)
        for name, (ds, model) in kits.items():
            res = check(client.post(f"/api/datasets/{ds}/training-kit",
                                    json={"base_model": model, "memory_gb": 8, "eval_dataset_id": ev,
                                          "model_name": "sample-model"}))
            archive = zipfile.ZipFile(io.BytesIO(res.content))
            top = archive.namelist()[0].split("/")[0]
            target = args.out / name
            for info in archive.infolist():
                rel = info.filename.split("/", 1)[1]
                path = target / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(archive.read(info))
                if info.external_attr >> 16 & 0o111:
                    path.chmod(0o755)
            print(f"{name}: {top} -> {target}")


if __name__ == "__main__":
    main()
