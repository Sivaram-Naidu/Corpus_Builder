"""Phase 3: dataset building with Hugging Face Datasets.

Formatting (CPT chunks, SFT from records and chats), document-level splits,
schema validation, and the export layout each trainer reads (MLX LM's
train/valid/test.jsonl, Parquet for Hugging Face, chat JSONL for managed APIs)."""

from __future__ import annotations

import io
import json
import zipfile
from typing import Any

import pytest
from datasets import load_dataset

from app.schemas.dataset import DatasetRequest
from app.services.datasets.building import split_rows
from app.services.datasets.formatting import FormatResult, Row, format_document, valid_chat

QA_CSV = (
    "question,answer\n"
    "What is Amazon S3?,Amazon S3 is an object storage service for storing and retrieving data.\n"
    "What is Amazon EC2?,Amazon EC2 provides resizable compute capacity in the cloud.\n"
    "What is AWS IAM?,IAM controls who can access which AWS resources and how.\n"
    "What is Amazon RDS?,RDS runs managed relational databases such as PostgreSQL and MySQL.\n"
)
CHAT_JSONL = "\n".join(json.dumps(r) for r in [
    {"messages": [{"role": "user", "content": "Define a VPC."},
                  {"role": "assistant", "content": "A VPC is an isolated virtual network in AWS."}]},
    {"conversations": [{"from": "human", "value": "What is Lambda?"},
                       {"from": "gpt", "value": "Lambda runs code without managing servers."}]},
    {"messages": [{"role": "assistant", "content": "Answer without a question."}]},
]) + "\n"
LONG_TEXT = "\n\n".join((f"Paragraph {i}: " + "Amazon S3 stores objects in buckets. " * 12).strip() for i in range(12))


def _fmt(request: DatasetRequest, content: str = "", metadata: dict[str, Any] | None = None) -> FormatResult:
    result = FormatResult()
    format_document("doc1", "f.txt", content, metadata or {}, request, result)
    return result


# --------------------------------------------------------------------------- #
# Formatting
# --------------------------------------------------------------------------- #

def test_cpt_splits_long_documents_at_paragraphs() -> None:
    result = _fmt(DatasetRequest(format="cpt_text", chunk_chars=1000), LONG_TEXT)
    assert len(result.rows) > 1
    assert all(r.data.keys() == {"text"} for r in result.rows)
    assert "\n\n".join(r.data["text"] for r in result.rows) == LONG_TEXT  # nothing lost
    assert [r.chunk for r in result.rows] == list(range(len(result.rows)))


def test_sft_fields_are_detected_or_mapped() -> None:
    record = {"Question": "What is S3?", "Answer": "Object storage.", "id": 7}
    alpaca = _fmt(DatasetRequest(format="sft_alpaca", min_chars=1), metadata={"record": record})
    assert alpaca.rows[0].data == {"instruction": "What is S3?", "input": "", "output": "Object storage."}
    mapped = _fmt(
        DatasetRequest(format="sft_prompt_completion", min_chars=1, fields={"instruction": "q_text", "output": "a_text"}),
        metadata={"record": {"q_text": "Hi?", "a_text": "Hello."}},
    )
    assert mapped.rows[0].data == {"prompt": "Hi?", "completion": "Hello."}
    missing = _fmt(DatasetRequest(format="sft_messages"), metadata={"record": {"title": "x", "body": "y"}})
    assert not missing.rows and missing.skipped == {"no_sft_fields": 1}
    plain = _fmt(DatasetRequest(format="sft_messages"), "plain text, no record")
    assert plain.skipped == {"no_record": 1}


def test_existing_chats_are_used_and_sharegpt_is_converted() -> None:
    sharegpt = {"conversations": [{"from": "human", "value": "Q?"}, {"from": "gpt", "value": "A."}]}
    result = _fmt(DatasetRequest(format="sft_messages", min_chars=1, system_prompt="Be brief."),
                  metadata={"record": sharegpt})
    assert result.rows[0].data["messages"] == [
        {"role": "system", "content": "Be brief."}, {"role": "user", "content": "Q?"},
        {"role": "assistant", "content": "A."},
    ]
    assert not valid_chat([{"role": "assistant", "content": "A."}])
    assert not valid_chat([{"role": "user", "content": "Q?"}, {"role": "user", "content": "Q2?"}])
    bad = _fmt(DatasetRequest(format="sft_messages"), metadata={"record": {"messages": "oops"}})
    assert bad.skipped == {"bad_messages": 1}


def test_incompatible_format_and_target_is_rejected() -> None:
    with pytest.raises(ValueError, match="does not read"):
        DatasetRequest(format="sft_alpaca", target="mlx")
    with pytest.raises(ValueError, match="does not read"):
        DatasetRequest(format="cpt_text", target="openai")


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #

def test_split_keeps_each_document_in_one_split_and_is_reproducible() -> None:
    rows = [Row({"text": f"{d}-{c}"}, f"doc{d}", "f", c, 3) for d in range(20) for c in range(3)]
    request = DatasetRequest(validation_fraction=0.2, test_fraction=0.1, seed=7)
    first = split_rows(rows, request)
    docs = {name: {r.document_id for r in part} for name, part in first.rows.items()}
    assert not (docs["train"] & docs["validation"]) and not (docs["train"] & docs["test"])
    assert len(docs["validation"]) == 4 and len(docs["test"]) == 2 and first.level == "document"
    again = split_rows(rows, request)
    assert [r.data for r in again.rows["validation"]] == [r.data for r in first.rows["validation"]]


def test_too_few_documents_fall_back_to_row_split_with_a_warning() -> None:
    rows = [Row({"text": f"chunk {c}"}, "only-doc", "f", c, 10) for c in range(10)]
    result = split_rows(rows, DatasetRequest(validation_fraction=0.2))
    assert result.level == "row" and len(result.rows["validation"]) == 2 and result.warnings


# --------------------------------------------------------------------------- #
# End to end through the API
# --------------------------------------------------------------------------- #

def _project(client: Any, files: dict[str, tuple[str, str]], curate: bool = True) -> str:
    pid = client.post("/api/projects", json={"name": "Datasets", "training_objective": "sft"}).json()["id"]
    upload = client.post(f"/api/projects/{pid}/upload",
                         files=[("files", (n, body.encode("utf-8"), mime)) for n, (body, mime) in files.items()]).json()
    assert len(upload["accepted"]) == len(files), upload
    assert client.post(f"/api/projects/{pid}/process", json={}).json()["status"] == "completed"
    if curate:
        assert client.post(f"/api/projects/{pid}/curate", json={"engine": "native"}).json()["status"] == "completed"
    return pid


def _build(client: Any, pid: str, **body: Any) -> dict[str, Any]:
    res = client.post(f"/api/projects/{pid}/datasets", json=body)
    assert res.status_code == 202, res.text
    job = res.json()
    assert job["status"] == "completed", job["message"]
    return client.get(f"/api/datasets/{job['result']['dataset_id']}").json()


def _zip(client: Any, dataset: dict[str, Any]) -> zipfile.ZipFile:
    res = client.get(dataset["download_url"])
    assert res.status_code == 200
    return zipfile.ZipFile(io.BytesIO(res.content))


def test_qa_csv_becomes_an_mlx_chat_dataset(client: Any) -> None:
    pid = _project(client, {"qa.csv": (QA_CSV, "text/csv")})
    docs = client.get(f"/api/projects/{pid}/documents").json()["items"]
    assert len(docs) == 4  # auto mode keeps question/answer tables as one record per row
    ds = _build(client, pid, name="AWS chat", format="sft_messages", target="mlx",
                system_prompt="You are an AWS expert.", validation_fraction=0.25)
    assert ds["row_count"] == 4 and ds["detected_fields"] == {"question → answer": 4}
    assert ds["split_files"] == {"train": "train", "validation": "valid"}
    archive = _zip(client, ds)
    names = set(archive.namelist())
    assert {"AWS-chat/train.jsonl", "AWS-chat/valid.jsonl", "AWS-chat/README.md",
            "AWS-chat/dataset_report.json", "AWS-chat/provenance/train.jsonl"} <= names
    lines = [json.loads(line) for line in archive.read("AWS-chat/train.jsonl").decode("utf-8").splitlines()]
    # mlx_lm.tuner.datasets.create_dataset picks the chat loader from the first row's keys.
    assert all(set(row) == {"messages"} for row in lines)
    assert lines[0]["messages"][0] == {"role": "system", "content": "You are an AWS expert."}
    readme = archive.read("AWS-chat/README.md").decode("utf-8")
    assert "mlx_lm.lora" in readme and "--mask-prompt" in readme and "--data ." in readme


def test_chat_jsonl_and_hf_parquet_export_load_with_datasets(client: Any, tmp_path: Any) -> None:
    pid = _project(client, {"chats.jsonl": (CHAT_JSONL, "application/jsonl")}, curate=False)
    ds = _build(client, pid, name="chats", format="sft_messages", target="hf", source="extracted",
                validation_fraction=0, min_chars=1)
    assert ds["row_count"] == 2 and ds["skipped"] == {"bad_messages": 1}
    archive = _zip(client, ds)
    archive.extractall(tmp_path)
    loaded = load_dataset("parquet", data_files={"train": str(tmp_path / "chats" / "data" / "train.parquet")})
    assert loaded["train"].num_rows == 2
    assert loaded["train"][1]["messages"][0] == {"role": "user", "content": "What is Lambda?"}


def test_cpt_dataset_from_curated_text(client: Any) -> None:
    pid = _project(client, {f"doc{i}.txt": (LONG_TEXT.replace("Amazon", f"Doc {i}"), "text/plain") for i in range(4)})
    ds = _build(client, pid, name="cpt", format="cpt_text", target="mlx", chunk_chars=1500, validation_fraction=0.25)
    assert ds["splits"]["train"]["rows"] > 3 and ds["splits"]["validation"]["documents"] == 1
    assert "--mask-prompt" not in ds["readme"].split("Low on memory")[0]  # not valid for text data


def test_dataset_build_errors_are_clear(client: Any) -> None:
    pid = _project(client, {"notes.txt": ("Plain notes without any question and answer fields. " * 3, "text/plain")},
                   curate=False)
    res = client.post(f"/api/projects/{pid}/datasets", json={"format": "cpt_text"})
    assert res.status_code == 422 and "Run curation first" in res.text
    job = client.post(f"/api/projects/{pid}/datasets", json={"format": "sft_messages", "source": "extracted"}).json()
    assert job["status"] == "failed" and "Not a structured record" in job["error"]


def test_system_info_lists_dataset_options(client: Any) -> None:
    info = client.get("/api/system/info").json()
    assert info["capabilities"]["hf_datasets"] is True
    assert info["dataset_options"]["target_formats"]["mlx"] == ["cpt_text", "sft_messages", "sft_prompt_completion"]
    assert info["dataset_defaults"]["format"] == "cpt_text"
    statuses = {f["name"]: f for f in client.get("/api/integrations").json()}
    assert statuses["hf_datasets"]["integrated"] and statuses["hf_datasets"]["available"]
