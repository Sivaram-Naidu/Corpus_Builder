"""Phase 5: preference (DPO) datasets from real preferences only, and evaluation
sets that are held out of later training builds."""

from __future__ import annotations

import io
import json
import zipfile
from typing import Any

import pytest
from sqlalchemy import create_engine, inspect

from app.schemas.dataset import DatasetRequest
from app.services.datasets.formatting import FormatResult, format_document, format_synthetic_pair


def _fmt(fmt: str, record: dict[str, Any], **kw: Any) -> FormatResult:
    result = FormatResult()
    format_document("doc1", "f.jsonl", "", {"record": record}, DatasetRequest(format=fmt, **kw), result)
    return result


# --------------------------------------------------------------------------- #
# Formatting (no API)

def test_preference_rows_from_explicit_prompts() -> None:
    r = _fmt("dpo_standard", {"prompt": "Sky colour?", "chosen": "Blue.", "rejected": "Green."})
    assert r.rows[0].data == {"prompt": "Sky colour?", "chosen": "Blue.", "rejected": "Green."}
    r = _fmt("dpo_conversational", {"question": "Sky colour?", "preferred": "Blue.", "non_preferred": "Green."},
             system_prompt="Be brief.")
    assert r.rows[0].data == {
        "prompt": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Sky colour?"}],
        "chosen": [{"role": "assistant", "content": "Blue."}],
        "rejected": [{"role": "assistant", "content": "Green."}],
    }
    # Field names can be set by hand.
    r = _fmt("dpo_standard", {"ask": "Q?", "good": "A", "bad": "B"},
             fields={"instruction": "ask", "chosen": "good", "rejected": "bad"})
    assert r.rows[0].data == {"prompt": "Q?", "chosen": "A", "rejected": "B"}


def test_preference_rows_with_implicit_prompts() -> None:
    convo = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"},
             {"role": "user", "content": "Sky colour?"}]
    r = _fmt("dpo_conversational", {"chosen": [*convo, {"role": "assistant", "content": "Blue."}],
                                    "rejected": [*convo, {"role": "assistant", "content": "Green."}]})
    assert r.rows[0].data["prompt"] == convo and r.rows[0].data["chosen"][0]["content"] == "Blue."
    # Anthropic HH transcripts: the prompt is everything up to the last shared "Assistant:".
    hh = "\n\nHuman: Sky colour?\n\nAssistant:"
    r = _fmt("dpo_standard", {"chosen": hh + " Blue.", "rejected": hh + " Green."})
    assert r.rows[0].data == {"prompt": "Human: Sky colour?\n\nAssistant:", "chosen": "Blue.", "rejected": "Green."}


def test_preference_records_that_are_not_real_preferences_are_skipped() -> None:
    assert _fmt("dpo_standard", {"prompt": "Q", "chosen": "Same", "rejected": "Same"}).skipped == {"same_answers": 1}
    assert _fmt("dpo_standard", {"question": "Q", "answer": "A"}).skipped == {"no_preference_fields": 1}
    assert _fmt("dpo_standard", {"chosen": "Blue.", "rejected": "Green."}).skipped == {"no_prompt": 1}


def test_evaluation_rows() -> None:
    r = _fmt("eval_qa", {"question": "What colour is the sky?", "expected_output": "Blue"})
    assert r.rows[0].data == {"id": "doc1", "input": "What colour is the sky?", "expected_output": "Blue"}
    chat = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": "Sky?"}, {"role": "assistant", "content": "Blue"}]
    r = _fmt("eval_qa", {"messages": chat})
    assert r.rows[0].data["input"] == "User: Hi\n\nAssistant: Hello\n\nUser: Sky?"
    assert r.rows[0].data["expected_output"] == "Blue"


def test_synthetic_pairs_give_preferences_only_when_corrected() -> None:
    req = DatasetRequest(format="dpo_standard", synthetic="only")
    result = FormatResult()
    format_synthetic_pair("p1", "d1", "f", "qa", "Q?", "Edited.", None, req, result, original_answer="Model.")
    format_synthetic_pair("p2", "d1", "f", "qa", "Q2?", "Untouched.", None, req, result)
    assert [r.data for r in result.rows] == [{"prompt": "Q?", "chosen": "Edited.", "rejected": "Model."}]
    assert result.skipped == {"not_edited": 1}


def test_evaluation_requests_have_one_split() -> None:
    req = DatasetRequest(format="eval_qa", validation_fraction=0.2, test_fraction=0.1)
    assert req.validation_fraction == 0 and req.test_fraction == 0
    with pytest.raises(ValueError, match="does not read"):
        DatasetRequest(format="dpo_standard", target="mlx")
    with pytest.raises(ValueError, match="does not read"):
        DatasetRequest(format="dpo_conversational", target="openai")


# --------------------------------------------------------------------------- #
# End to end

def _project(client: Any, files: dict[str, tuple[str, str]], curate: bool = True) -> str:
    pid = client.post("/api/projects", json={"name": "P5", "training_objective": "dpo"}).json()["id"]
    upload = client.post(f"/api/projects/{pid}/upload",
                         files=[("files", (n, b.encode(), m)) for n, (b, m) in files.items()]).json()
    assert len(upload["accepted"]) == len(files), upload
    assert client.post(f"/api/projects/{pid}/process", json={}).json()["status"] == "completed"
    if curate:
        assert client.post(f"/api/projects/{pid}/curate", json={"engine": "native"}).json()["status"] == "completed"
    return pid


def _build(client: Any, pid: str, **body: Any) -> dict[str, Any]:
    job = client.post(f"/api/projects/{pid}/datasets", json=body)
    assert job.status_code == 202, job.text
    job = job.json()
    assert job["status"] == "completed", job["message"]
    return client.get(f"/api/datasets/{job['result']['dataset_id']}").json()


def _rows(client: Any, ds: dict[str, Any], name: str) -> list[dict[str, Any]]:
    archive = zipfile.ZipFile(io.BytesIO(client.get(ds["download_url"]).content))
    path = next(n for n in archive.namelist() if n.endswith(name))
    return [json.loads(line) for line in archive.read(path).decode().splitlines()]


def test_preference_csv_is_kept_as_rows_and_exports_for_trl(client: Any, tmp_path: Any) -> None:
    csv = "prompt,chosen,rejected\n" + "".join(
        f"What is {n}?,{n} is a well-documented AWS service.,No idea.\n" for n in ("S3", "EC2", "IAM", "RDS"))
    pid = _project(client, {"prefs.csv": (csv, "text/csv")})
    ds = _build(client, pid, name="prefs", format="dpo_conversational", target="hf", validation_fraction=0.25)
    assert ds["row_count"] == 4 and ds["detected_fields"] == {"prompt → chosen / rejected": 4}
    assert set(ds["splits"]) >= {"train", "validation"} and ds["splits"]["validation"]["rows"] == 1
    row = _rows(client, ds, "data/train.jsonl")[0]
    assert row["prompt"][0]["role"] == "user" and row["chosen"][0]["role"] == "assistant"
    assert "DPOTrainer" in ds["readme"] and "real preference" in ds["readme"]

    # The Parquet export loads with Hugging Face Datasets in TRL's column layout.
    from datasets import load_dataset
    archive = zipfile.ZipFile(io.BytesIO(client.get(ds["download_url"]).content))
    archive.extractall(tmp_path)
    parquet = next(tmp_path.rglob("train.parquet"))
    loaded = load_dataset("parquet", data_files=str(parquet))["train"]
    assert loaded.column_names == ["prompt", "chosen", "rejected"]

    res = client.post(f"/api/projects/{pid}/datasets", json={"format": "dpo_standard", "target": "mlx"})
    assert res.status_code == 422


def test_evaluation_set_is_held_out_of_training_builds(client: Any) -> None:
    csv = "question,answer\n" + "".join(
        f"Question number {i} about AWS?,This is the reference answer number {i}.\n" for i in range(10))
    pid = _project(client, {"qa.csv": (csv, "text/csv")})

    ev = _build(client, pid, name="eval", format="eval_qa", target="hf", validation_fraction=0.2)
    assert ev["row_count"] == 10 and ev["splits"]["test"]["rows"] == 10 and ev["splits"]["train"]["rows"] == 0
    assert ev["held_out_documents"] == 10
    items = _rows(client, ev, "data/test.jsonl")
    assert set(items[0]) == {"id", "input", "expected_output"}
    assert "Held out from training" in ev["readme"]

    # Every document is now held out: a training build has nothing left...
    res = client.post(f"/api/projects/{pid}/datasets", json={"format": "sft_messages", "target": "mlx"}).json()
    assert res["status"] == "failed" and "Held out for one of this project's evaluation sets" in res["error"]
    # ...unless the build opts out of the exclusion.
    ds = _build(client, pid, format="sft_messages", target="mlx", exclude_held_out=False)
    assert ds["row_count"] == 10 and ds["held_out_skipped"] == 0

    # Delete the evaluation set: the documents are available again.
    assert client.delete(f"/api/datasets/{ev['id']}").status_code == 204
    ds = _build(client, pid, format="sft_messages", target="mlx")
    assert ds["row_count"] == 10


def test_partial_hold_out_keeps_the_rest(client: Any) -> None:
    from app.database.session import session_scope
    from app.models import DatasetExport

    csv = "question,answer\n" + "".join(f"Q{i} about AWS services?,Answer {i} with detail.\n" for i in range(6))
    pid = _project(client, {"qa.csv": (csv, "text/csv")})
    docs = client.get(f"/api/projects/{pid}/documents", params={"limit": 10}).json()["items"]
    ev = _build(client, pid, name="eval", format="eval_qa", target="hf")
    # Narrow the evaluation set to two documents (as if it had been built from them alone).
    with session_scope() as db:
        row = db.get(DatasetExport, ev["id"])
        row.report = {**row.report, "held_out": {"document_ids": [docs[0]["id"], docs[1]["id"]], "pair_ids": []}}
        db.commit()
    ds = _build(client, pid, format="sft_prompt_completion", target="hf")
    assert ds["row_count"] == 4 and ds["held_out_skipped"] == 2
    assert ds["skipped"] == {"held_out": 2}


def test_corrected_synthetic_pairs_become_preferences(client: Any) -> None:
    from app.database.session import session_scope
    from app.models import SyntheticPair

    pid = _project(client, {"s3.txt": ("Amazon S3 stores objects in buckets. Objects can be 5 TB.", "text/plain")})
    doc = client.get(f"/api/projects/{pid}/documents").json()["items"][0]["id"]
    with session_scope() as db:
        for i, q in enumerate(["What does S3 store?", "How big can an object be?", "Is S3 a database?"]):
            db.add(SyntheticPair(project_id=pid, job_id="j", document_id=doc, source_file="s3.txt",
                                 source_title="s3", kind="qa", question=q, answer=f"Model answer {i}.",
                                 status="pending", model="m"))
        db.commit()
    pairs = {p["question"]: p for p in client.get(f"/api/projects/{pid}/synthetic/pairs").json()["items"]}
    first, second = pairs["What does S3 store?"], pairs["How big can an object be?"]

    res = client.post(f"/api/projects/{pid}/datasets", json={"format": "dpo_standard", "synthetic": "only"})
    assert res.status_code == 422 and "real preference" in res.json()["detail"]

    edited = client.patch(f"/api/synthetic/pairs/{first['id']}",
                          json={"answer": "Objects (files) in buckets.", "status": "approved"}).json()
    assert edited["original_answer"] == "Model answer 0." and edited["edited"]
    again = client.patch(f"/api/synthetic/pairs/{first['id']}", json={"answer": "Objects in buckets."}).json()
    assert again["original_answer"] == "Model answer 0.", "the model's text is kept from the first edit"
    client.patch(f"/api/synthetic/pairs/{second['id']}", json={"status": "approved"})  # approved, not corrected

    ds = _build(client, pid, format="dpo_standard", target="hf", synthetic="only")
    assert ds["row_count"] == 1 and ds["skipped"] == {"not_edited": 1}
    row = _rows(client, ds, "data/train.jsonl")[0]
    assert row == {"prompt": "What does S3 store?", "chosen": "Objects in buckets.", "rejected": "Model answer 0."}

    # Approved pairs in an evaluation set are then held out of SFT builds.
    ev = _build(client, pid, name="eval", format="eval_qa", target="hf", synthetic="only")
    assert ev["row_count"] == 2 and ev["held_out_pairs"] == 2
    res = client.post(f"/api/projects/{pid}/datasets",
                      json={"format": "sft_messages", "target": "mlx", "synthetic": "only"}).json()
    assert res["status"] == "failed" and "Held out" in res["error"]


def test_old_databases_get_the_new_columns(tmp_path: Any) -> None:
    from app.database.session import _add_missing_columns

    engine = create_engine(f"sqlite:///{(tmp_path / 'old.db').as_posix()}")
    with engine.begin() as conn:
        conn.exec_driver_sql("CREATE TABLE synthetic_pairs (id TEXT PRIMARY KEY, answer TEXT)")
        conn.exec_driver_sql("INSERT INTO synthetic_pairs VALUES ('a', 'x')")
    _add_missing_columns(engine)
    _add_missing_columns(engine)  # idempotent
    columns = {c["name"] for c in inspect(engine).get_columns("synthetic_pairs")}
    assert {"original_answer", "original_reasoning"} <= columns
    engine.dispose()
