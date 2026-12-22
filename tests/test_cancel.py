"""Phase 8: cancelling a running job stops it at its next checkpoint and keeps finished work."""

from __future__ import annotations

from typing import Any

import pytest

from tests.test_synthetic import (  # noqa: F401  (fixtures)
    DOC_IAM, DOC_S3, FakeModel, _project, _use_local, fake_model, real_sdk, reset_llm_settings, sdk_only,
)


def _request_cancel(job_type: str) -> None:
    """What POST /jobs/{id}/cancel does, from another thread while the job runs."""
    from app.database.session import session_scope
    from app.models import Job

    with session_scope() as db:
        for job in db.query(Job).filter(Job.job_type == job_type, Job.status == "running"):
            job.cancel_requested = True
        db.commit()


def test_cancel_endpoint_rules(client: Any) -> None:
    pid = _project(client, {"s3.txt": DOC_S3}, curate=False)
    done = client.get("/api/jobs").json()[0]
    assert done["project_id"] == pid and done["status"] == "completed" and done["cancel_requested"] is False
    res = client.post(f"/api/jobs/{done['id']}/cancel")
    assert res.status_code == 409 and "already finished" in res.json()["detail"]
    assert client.post("/api/jobs/nope/cancel").status_code == 404


def test_cancelled_extraction_keeps_finished_files(client: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.services.pipeline import runner

    real = runner.extract_source_file
    real_cleanup = runner.remove_stale_extraction_artifacts
    calls = []

    def counting(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return real(*args, **kwargs)

    def cleanup_then_cancel(*args: Any, **kwargs: Any) -> Any:
        real_cleanup(*args, **kwargs)
        if len(calls) == 1:  # the first file is extracted and committed; the cancel arrives now
            _request_cancel("process")

    monkeypatch.setattr(runner, "extract_source_file", counting)
    monkeypatch.setattr(runner, "remove_stale_extraction_artifacts", cleanup_then_cancel)
    pid = client.post("/api/projects", json={"name": "Cancel", "training_objective": "sft"}).json()["id"]
    files = [("files", (f"doc{i}.txt", f"Document {i} about Amazon S3 storage classes and buckets.".encode(), "text/plain"))
             for i in range(3)]
    client.post(f"/api/projects/{pid}/upload", files=files)
    job = client.post(f"/api/projects/{pid}/process", json={}).json()
    assert job["status"] == "failed" and job["error"].startswith("Cancelled"), job
    assert len(calls) == 1, "stops before the next file"
    statuses = sorted(f["status"] for f in client.get(f"/api/projects/{pid}/files").json())
    assert statuses.count("extracted") == 1 and "processing" not in statuses, statuses
    # The project is not blocked: processing the rest works.
    monkeypatch.setattr(runner, "extract_source_file", real)
    monkeypatch.setattr(runner, "remove_stale_extraction_artifacts", real_cleanup)
    assert client.post(f"/api/projects/{pid}/process", json={}).json()["status"] == "completed"


@sdk_only
def test_cancelled_generation_keeps_pairs_of_finished_documents(
        client: Any, real_sdk: None, fake_model: tuple[str, FakeModel], monkeypatch: pytest.MonkeyPatch) -> None:
    url, model = fake_model
    _use_local(client, url)
    pid = _project(client, {"s3.txt": DOC_S3, "iam.txt": DOC_IAM})

    original = model.reply
    generated = []

    def reply(prompt: str) -> str:
        text = original(prompt)
        if "Here you go" in text:  # a generation call: cancel during the first document
            generated.append(1)
            if len(generated) == 1:
                _request_cancel("synthetic")
        return text

    monkeypatch.setattr(model, "reply", reply)
    job = client.post(f"/api/projects/{pid}/synthetic",
                      json={"pairs_per_document": 5, "min_document_chars": 50, "judge": False}).json()
    assert job["status"] == "failed" and job["error"].startswith("Cancelled. Kept"), job
    pairs = client.get(f"/api/projects/{pid}/synthetic/pairs").json()["items"]
    assert pairs and len({p["source_file"] for p in pairs}) == 1, "only the first document's pairs"
    assert f"Kept {len(pairs)} pair(s)" in job["error"]
    # The stop lands right after the first document; at most one request for the next may already be out.
    assert len(generated) <= 2
