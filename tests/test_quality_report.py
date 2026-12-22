"""Phase 8: quality overview and processing report."""

from __future__ import annotations

import json
from typing import Any


def _project(client: Any) -> str:
    pid = client.post("/api/projects", json={"name": "Report demo", "training_objective": "sft"}).json()["id"]
    body = "Amazon S3 stores objects in buckets and is designed for durability. " * 8
    files = [("files", ("s3.txt", body.encode(), "text/plain")),
             ("files", ("copy.txt", (body + " ").encode(), "text/plain")),  # exact duplicate after cleaning
             ("files", ("qa.csv", ("question,answer\n" + "".join(
                 f"Question {i} about Amazon S3 storage?,Reference answer {i} with some detail.\n" for i in range(6))).encode(),
                 "text/csv"))]
    assert len(client.post(f"/api/projects/{pid}/upload", files=files).json()["accepted"]) == 3
    assert client.post(f"/api/projects/{pid}/process", json={}).json()["status"] == "completed"
    return pid


def test_quality_before_and_after_curation(client: Any) -> None:
    pid = _project(client)
    q = client.get(f"/api/projects/{pid}/quality").json()
    assert not q["curated"] and any(f["title"] == "Not curated yet" for f in q["findings"])
    assert q["funnel"][0] == {"stage": "Files uploaded", "count": 3}

    assert client.post(f"/api/projects/{pid}/curate", json={"engine": "native"}).json()["status"] == "completed"
    q = client.get(f"/api/projects/{pid}/quality").json()
    t = q["totals"]
    assert q["curated"] and t["documents"] == 8 and t["kept"] + t["duplicates"] + t["rejected"] == 8
    assert t["duplicates"] >= 1
    assert sum(b["count"] for b in q["lengths"]["histogram"]) == t["kept"]
    assert q["funnel"][-1]["stage"] == "Documents kept by curation"
    assert any(f["title"].startswith("Small corpus") for f in q["findings"])
    assert {f["severity"] for f in q["findings"]} <= {"critical", "warning", "info", "good"}

    # A training dataset without an evaluation set gets a suggestion to build one.
    job = client.post(f"/api/projects/{pid}/datasets", json={"format": "sft_messages", "target": "hf"}).json()
    assert job["status"] == "completed", job["message"]
    q = client.get(f"/api/projects/{pid}/quality").json()
    assert q["funnel"][-1]["stage"].startswith("Rows in latest dataset")
    assert any(f["title"] == "No evaluation set" for f in q["findings"])


def test_processing_report_markdown_and_json(client: Any) -> None:
    from app.database.session import session_scope
    from app.models import Job

    pid = _project(client)
    assert client.post(f"/api/projects/{pid}/curate", json={"engine": "native"}).json()["status"] == "completed"
    # A secret that somehow got into a job's settings must never reach the report.
    with session_scope() as db:
        job = db.query(Job).filter(Job.project_id == pid).first()
        job.config = {**job.config, "connection": {"api_key": "sk-test-SECRET-123", "model": "m"}}
        db.commit()

    md = client.get(f"/api/projects/{pid}/report", params={"format": "md"})
    assert md.status_code == 200 and md.headers["content-type"].startswith("text/markdown")
    assert 'filename="report-demo-processing-report.md"' in md.headers["content-disposition"]
    text = md.text
    for heading in ("# Processing report: Report demo", "## Summary", "## Findings", "## Engines", "## Sources", "## Jobs"):
        assert heading in text, heading
    assert "s3.txt" in text and "Extraction" in text and "Curation" in text

    raw = client.get(f"/api/projects/{pid}/report", params={"format": "json"})
    assert raw.status_code == 200
    report = json.loads(raw.text)
    assert "sk-test-SECRET-123" not in raw.text and "sk-test-SECRET-123" not in text
    assert report["report_version"] == 1 and report["project"]["name"] == "Report demo"
    assert {s["file"] for s in report["sources"]} == {"s3.txt", "copy.txt", "qa.csv"}
    assert all(len(s["sha256"]) == 64 for s in report["sources"])
    types = [j["type"] for j in report["jobs"]]
    assert types == ["process", "curate"]
    assert all(j["config_hash"] and j["app_version"] for j in report["jobs"])
    assert any(j["config"].get("connection", {}).get("api_key") == "[redacted]" for j in report["jobs"])
    assert report["quality"]["totals"]["documents"] == 8

    assert client.get(f"/api/projects/{pid}/report", params={"format": "pdf"}).status_code == 422
    assert client.get("/api/projects/nope/report").status_code == 404
