"""Regression tests for the issues found in the Phase 5–7 review."""

from __future__ import annotations

from typing import Any

from app.schemas.dataset import DatasetRequest
from app.services.datasets.formatting import FormatResult, format_document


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


def _prefs(fmt: str, record: dict[str, Any]) -> FormatResult:
    result = FormatResult()
    format_document("d1", "prefs.jsonl", "", {"record": record},
                    DatasetRequest(name="x", format=fmt, target="hf"), result)
    return result


def test_ultrafeedback_rows_with_prompt_and_full_conversations() -> None:
    record = {"prompt": "What is 2+2?",
              "chosen": [{"role": "user", "content": "What is 2+2?"}, {"role": "assistant", "content": "4"}],
              "rejected": [{"role": "user", "content": "What is 2+2?"}, {"role": "assistant", "content": "5"}]}
    std = _prefs("dpo_standard", record)
    assert [r.data for r in std.rows] == [{"prompt": "What is 2+2?", "chosen": "4", "rejected": "5"}], std.skipped
    conv = _prefs("dpo_conversational", record).rows[0].data
    assert conv["prompt"] == [{"role": "user", "content": "What is 2+2?"}]
    assert conv["chosen"] == [{"role": "assistant", "content": "4"}]


def test_anthropic_hh_transcripts_become_real_turns() -> None:
    record = {"chosen": "\n\nHuman: Hi there\n\nAssistant: Hello!\n\nHuman: What is 2+2?\n\nAssistant: 4",
              "rejected": "\n\nHuman: Hi there\n\nAssistant: Hello!\n\nHuman: What is 2+2?\n\nAssistant: 5"}
    conv = _prefs("dpo_conversational", record).rows[0].data
    assert conv["prompt"] == [{"role": "user", "content": "Hi there"}, {"role": "assistant", "content": "Hello!"},
                              {"role": "user", "content": "What is 2+2?"}]
    assert conv["chosen"][0]["content"] == "4" and conv["rejected"][0]["content"] == "5"
    std = _prefs("dpo_standard", record).rows[0].data  # the standard format keeps the transcript's own text
    assert std["prompt"].endswith("Human: What is 2+2?\n\nAssistant:") and std["chosen"] == "4"
    # Answers that share a beginning containing "Assistant:" are not cut inside the answer.
    tricky = {"chosen": "\n\nHuman: Q?\n\nAssistant: Sure. Assistant: says 4",
              "rejected": "\n\nHuman: Q?\n\nAssistant: Sure. Assistant: says 5"}
    row = _prefs("dpo_standard", tricky).rows[0].data
    assert row["chosen"] == "Sure. Assistant: says 4" and row["prompt"] == "Human: Q?\n\nAssistant:"


def test_eval_set_from_synthetic_pairs_holds_out_only_those_pairs(client: Any) -> None:
    from app.database.session import session_scope
    from app.models import SyntheticPair

    text = "Amazon S3 stores objects in buckets. Objects can be up to 5 TB in size. " * 3
    pid = _project(client, {"s3.txt": (text, "text/plain")})
    doc = client.get(f"/api/projects/{pid}/documents").json()["items"][0]["id"]
    with session_scope() as db:
        for i in range(4):
            db.add(SyntheticPair(project_id=pid, job_id="j", document_id=doc, source_file="s3.txt", source_title="s3",
                                 kind="qa", question=f"Question {i} about Amazon S3?", answer=f"Reference answer {i}.",
                                 status="approved", model="m"))
        db.commit()
    ids = [p["id"] for p in client.get(f"/api/projects/{pid}/synthetic/pairs").json()["items"]]
    for pair_id in ids[2:]:  # only two pairs go into the evaluation set
        client.patch(f"/api/synthetic/pairs/{pair_id}", json={"status": "pending"})
    ev = _build(client, pid, name="eval", format="eval_qa", target="hf", synthetic="only")
    assert ev["held_out_pairs"] == 2 and ev["held_out_documents"] == 0
    for pair_id in ids[2:]:
        client.patch(f"/api/synthetic/pairs/{pair_id}", json={"status": "approved"})
    # The source document and its other pairs stay available for training.
    cpt = _build(client, pid, format="cpt_text", target="hf")
    assert cpt["row_count"] >= 1 and cpt["held_out_skipped"] == 0
    sft = _build(client, pid, format="sft_messages", target="hf", synthetic="only")
    assert sft["row_count"] == 2 and sft["held_out_skipped"] == 2


def test_hold_out_survives_re_extraction(client: Any) -> None:
    csv = "question,answer\n" + "".join(f"Question {i} about AWS services?,Reference answer {i}.\n" for i in range(4))
    pid = _project(client, {"qa.csv": (csv, "text/csv")})
    before = {d["id"] for d in client.get(f"/api/projects/{pid}/documents").json()["items"]}
    _build(client, pid, name="eval", format="eval_qa", target="hf")
    again = client.post(f"/api/projects/{pid}/process", json={"reprocess": True}).json()
    assert again["status"] == "completed"
    after = {d["id"] for d in client.get(f"/api/projects/{pid}/documents").json()["items"]}
    res = client.post(f"/api/projects/{pid}/datasets",
                      json={"format": "sft_messages", "target": "hf", "source": "extracted"}).json()
    assert res["status"] == "failed" and "Held out" in res["error"], (before == after, res)


def test_training_kit_warns_when_data_may_overlap_the_eval_set(client: Any) -> None:
    csv = "question,answer\n" + "".join(f"Question {i} about AWS services?,Reference answer {i}.\n" for i in range(8))
    pid = _project(client, {"qa.csv": (csv, "text/csv")})
    sft = _build(client, pid, format="sft_messages", target="mlx")  # built before the evaluation set
    ev = _build(client, pid, name="eval", format="eval_qa", target="hf")
    plan = client.post(f"/api/datasets/{sft['id']}/training-plan",
                       json={"memory_gb": 16, "eval_dataset_id": ev["id"]}).json()
    assert any("built before the evaluation set" in w for w in plan["warnings"]), plan["warnings"]


def test_synthetic_summary_counts_corrected_pairs(client: Any) -> None:
    from app.database.session import session_scope
    from app.models import SyntheticPair

    pid = _project(client, {"s3.txt": ("Amazon S3 stores objects in buckets for later use.", "text/plain")}, curate=False)
    with session_scope() as db:
        for i in range(3):
            db.add(SyntheticPair(project_id=pid, job_id="j", source_file="s3.txt", source_title="s3", kind="qa",
                                 question=f"Q{i}?", answer=f"A{i}.", status="approved", model="m",
                                 original_answer="Model text." if i else None))
        db.commit()
    assert client.get(f"/api/projects/{pid}/synthetic/summary").json()["corrected_approved"] == 2
