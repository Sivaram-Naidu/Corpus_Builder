"""End-to-end API flow: create project -> upload -> process -> browse documents."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient


def _create_project(client: TestClient, name: str = "Test project") -> dict[str, Any]:
    response = client.post(
        "/api/projects",
        json={"name": name, "description": "d", "target_model": "Qwen/Qwen2.5-7B", "training_objective": "cpt"},
    )
    assert response.status_code == 201, response.text
    return response.json()


def _upload(client: TestClient, project_id: str, paths: list[Path], mime: str | None = None) -> dict[str, Any]:
    files = [("files", (p.name, p.read_bytes(), mime or "application/octet-stream")) for p in paths]
    response = client.post(f"/api/projects/{project_id}/upload", files=files)
    assert response.status_code == 201, response.text
    return response.json()


def test_project_validation(client: TestClient) -> None:
    response = client.post("/api/projects", json={"name": "", "training_objective": "cpt"})
    assert response.status_code == 422
    response = client.post("/api/projects", json={"name": "x", "training_objective": "pretraining"})
    assert response.status_code == 422
    assert client.get("/api/projects/does-not-exist").status_code == 404


def test_full_extraction_flow(client: TestClient, sample_dir: Path) -> None:
    project = _create_project(client)
    pid = project["id"]
    paths = sorted(p for p in sample_dir.iterdir() if p.is_file())
    result = _upload(client, pid, paths)
    assert result["rejected"] == []
    assert len(result["accepted"]) == len(paths)

    # Raw files are preserved, read-only, and stored under server-generated names.
    from app.services.storage import get_storage, raw_file_key

    storage = get_storage()
    for item in result["accepted"]:
        with storage.local_path(raw_file_key(pid, item["id"], item["extension"])) as raw:
            assert not os.access(raw, os.W_OK)
            assert item["original_filename"] not in raw.name

    job = client.post(f"/api/projects/{pid}/process", json={}).json()
    assert job["status"] == "completed", job
    assert [s["status"] for s in job["stages"]] == ["completed", "completed"]
    assert job["config_hash"] and job["config"]["extraction"]["pdf_engine"] == "pymupdf"

    files = client.get(f"/api/projects/{pid}/files").json()
    assert all(f["status"] == "extracted" for f in files)
    jsonl = next(f for f in files if f["format"] == "jsonl")
    assert any("invalid JSON" in w for w in jsonl["extraction_info"]["warnings"])

    page = client.get(f"/api/projects/{pid}/documents", params={"limit": 200}).json()
    assert page["total"] >= len(paths)
    pdf_doc = next(d for d in page["items"] if d["format"] == "pdf")
    assert pdf_doc["page_start"] == 1 and pdf_doc["language"] == "en"

    detail = client.get(f"/api/documents/{pdf_doc['id']}").json()
    assert "object storage service" in detail["content"]
    assert detail["provenance"]["source_sha256"] == next(
        f["sha256"] for f in files if f["format"] == "pdf"
    )
    assert detail["full_metadata"]["pages"][0]["page"] == 1

    project_out = client.get(f"/api/projects/{pid}").json()
    assert project_out["processed_file_count"] == len(paths)
    assert project_out["document_count"] == page["total"]

    # Nothing pending -> 422 unless reprocess is requested; reprocess keeps ids stable.
    assert client.post(f"/api/projects/{pid}/process", json={}).status_code == 422
    again = client.post(f"/api/projects/{pid}/process", json={"reprocess": True}).json()
    assert again["status"] == "completed"
    page2 = client.get(f"/api/projects/{pid}/documents", params={"limit": 200}).json()
    assert sorted(d["id"] for d in page2["items"]) == sorted(d["id"] for d in page["items"])

    filtered = client.get(f"/api/projects/{pid}/documents", params={"q": "eleven nines"}).json()
    assert filtered["total"] == 1

    stats = client.get("/api/stats").json()
    assert stats["total_projects"] >= 1 and stats["extracted_documents"] >= page["total"]


def test_upload_rejections_and_duplicates(client: TestClient, tmp_path: Path) -> None:
    pid = _create_project(client, "Rejections")["id"]
    good = tmp_path / "good.txt"
    good.write_text("Some useful text for the corpus.", encoding="utf-8")
    exe = tmp_path / "evil.exe"
    exe.write_bytes(b"MZ" + b"\x00" * 64)
    disguised = tmp_path / "disguised.txt"
    disguised.write_bytes(b"MZ\x90\x00" + b"\x00" * 64)
    traversal = tmp_path / "trav.txt"
    traversal.write_text("Another text.", encoding="utf-8")

    files = [
        ("files", ("good.txt", good.read_bytes(), "text/plain")),
        ("files", ("evil.exe", exe.read_bytes(), "application/octet-stream")),
        ("files", ("disguised.txt", disguised.read_bytes(), "text/plain")),
        ("files", ("../../../trav.txt", traversal.read_bytes(), "text/plain")),
        ("files", ("copy-of-good.txt", good.read_bytes(), "text/plain")),
    ]
    result = client.post(f"/api/projects/{pid}/upload", files=files).json()
    accepted = {f["original_filename"] for f in result["accepted"]}
    rejected = {r["filename"]: r["error"] for r in result["rejected"]}
    assert accepted == {"good.txt", "trav.txt"}
    assert "Unsupported" in rejected["evil.exe"]
    assert "executable" in rejected["disguised.txt"]
    assert "already uploaded" in rejected["copy-of-good.txt"]


def test_corrupted_file_fails_gracefully(client: TestClient, tmp_path: Path) -> None:
    pid = _create_project(client, "Corrupted")["id"]
    bad_pdf = tmp_path / "broken.pdf"
    bad_pdf.write_bytes(b"%PDF-1.4\n garbage garbage")
    good = tmp_path / "ok.md"
    good.write_text("# Fine\n\nThis one works.", encoding="utf-8")
    _upload(client, pid, [bad_pdf, good])

    job = client.post(f"/api/projects/{pid}/process", json={}).json()
    assert job["status"] == "completed_with_errors"
    extraction = next(s for s in job["stages"] if s["name"] == "extraction")
    assert extraction["stats"]["files_failed"] == 1

    files = {f["original_filename"]: f for f in client.get(f"/api/projects/{pid}/files").json()}
    assert files["broken.pdf"]["status"] == "failed"
    assert "corrupted" in files["broken.pdf"]["error"]
    assert files["ok.md"]["status"] == "extracted"

    jobs = client.get(f"/api/projects/{pid}/jobs").json()
    assert client.get(f"/api/jobs/{jobs[0]['id']}").json()["id"] == job["id"]


def test_process_rejects_unknown_options(client: TestClient) -> None:
    pid = _create_project(client, "Options")["id"]
    response = client.post(f"/api/projects/{pid}/process", json={"extraction": {"bogus": True}})
    assert response.status_code == 422


def test_system_info(client: TestClient) -> None:
    info = client.get("/api/system/info").json()
    assert {f["extension"] for f in info["supported_formats"]} >= {".pdf", ".docx", ".jsonl", ".md"}
    assert "docling" in info["capabilities"]
