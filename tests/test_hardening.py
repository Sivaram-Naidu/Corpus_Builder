"""Regression tests for the bugs found in the Phase 1-2 review (2026-12-22).

Each test reproduces a reviewed failure scenario: a slow user regex hanging a
job, verdicts left dangling after re-extraction, native language rules
rejecting documents with no stored language, two active jobs on one project,
orphaned worker processes, stale extraction artifacts and an unreadable
curated record breaking the document view."""

from __future__ import annotations

import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.exc import IntegrityError

from app.core.enums import JobStatus
from app.integrations import environments as env_mod
from app.schemas.curation import CleaningOptions
from app.services.cleaning import clean_text
from app.utils.user_regex import SlowPatternError
from tests.test_curation import _docs_by_file, _project_with_texts

ENGLISH = "The quick brown fox jumps over the lazy dog near the river bank today. " * 3


# --------------------------------------------------------------------------- #
# Custom patterns can't hang a job (ReDoS)
# --------------------------------------------------------------------------- #

def test_pathological_custom_pattern_is_rejected_when_submitted(client: Any) -> None:
    with pytest.raises(ValueError, match="took too long"):
        CleaningOptions(custom_patterns=[r"(a|aa)+b"])
    pid = _project_with_texts(client, {"a.txt": ENGLISH}, name="ReDoS")
    res = client.post(f"/api/projects/{pid}/curate", json={"engine": "native", "cleaning": {"custom_patterns": [r"(a|aa)+b"]}})
    assert res.status_code == 422 and "took too long" in res.text


def test_slow_pattern_that_passes_the_probe_stops_with_a_clear_error() -> None:
    # model_construct skips validation, as if a pattern slipped past the probe.
    options = CleaningOptions.model_construct(
        fix_unicode=True, remove_control_chars=True, normalize_whitespace=True,
        remove_boilerplate=True, custom_patterns=[r"(x|xx)+y"],
    )
    started = time.monotonic()
    with pytest.raises(SlowPatternError, match=r"\(x\|xx\)\+y"):
        clean_text("x" * 60 + "\nreal text", options)
    assert time.monotonic() - started < 2


def test_ordinary_custom_patterns_still_work() -> None:
    options = CleaningOptions(custom_patterns=[r"copyright \d{4}.*", r"(a+)+b"])
    assert clean_text("Copyright 2024 ACME\nkeep me", options).text == "keep me"


# --------------------------------------------------------------------------- #
# Curation state stays consistent with extraction
# --------------------------------------------------------------------------- #

def _file_id(client: Any, pid: str, name: str) -> str:
    return next(f["id"] for f in client.get(f"/api/projects/{pid}/files").json() if f["original_filename"] == name)


def test_reextracting_a_keeper_clears_its_duplicates_verdicts(client: Any) -> None:
    pid = _project_with_texts(client, {"a.txt": ENGLISH, "b.txt": ENGLISH.upper()}, name="Keeper")
    job = client.post(f"/api/projects/{pid}/curate", json={"engine": "native"}).json()
    assert job["result"]["duplicates_removed"] == 1
    docs = _docs_by_file(client, pid)
    keeper = "a.txt" if docs["a.txt"]["curation"]["status"] == "kept" else "b.txt"
    other = "b.txt" if keeper == "a.txt" else "a.txt"
    assert docs[other]["curation"]["status"] == "duplicate"

    res = client.post(f"/api/projects/{pid}/process", json={"file_ids": [_file_id(client, pid, keeper)]})
    assert res.status_code == 202, res.text
    summary = client.get(f"/api/projects/{pid}/curation").json()
    # Neither document is left excluded as a duplicate of something no longer curated.
    assert summary["duplicates"] == 0 and summary["not_curated"] == 2


def test_reextraction_keeps_one_artifact_per_file_and_documents_readable(client: Any) -> None:
    from app.core.config import get_settings

    pid = _project_with_texts(client, {"a.txt": ENGLISH}, name="Artifacts")
    fid = _file_id(client, pid, "a.txt")
    for _ in range(2):
        assert client.post(f"/api/projects/{pid}/process", json={"file_ids": [fid]}).status_code == 202
    extracted = get_settings().storage_root / "projects" / pid / "extracted"
    artifacts = [p.name for p in extracted.iterdir() if p.name.startswith(fid)]
    assert len(artifacts) == 1, artifacts  # older runs' outputs were removed
    assert not any(p.name.endswith(".tmp") for p in extracted.iterdir())
    doc = client.get(f"/api/projects/{pid}/documents").json()["items"][0]
    assert client.get(f"/api/documents/{doc['id']}").json()["content"].startswith("The quick brown fox")


def test_native_language_rule_works_without_extraction_language(client: Any) -> None:
    pid = _project_with_texts(client, {"en.txt": ENGLISH}, name="NoLang")
    fid = _file_id(client, pid, "en.txt")
    res = client.post(f"/api/projects/{pid}/process", json={"file_ids": [fid], "extraction": {"detect_language": False}})
    assert res.status_code == 202
    assert client.get(f"/api/projects/{pid}/documents").json()["items"][0]["language"] is None

    job = client.post(f"/api/projects/{pid}/curate", json={"engine": "native", "filtering": {"languages": ["en"]}}).json()
    assert job["status"] == "completed", job["message"]
    assert job["result"]["documents_kept"] == 1, job["result"]


def test_unreadable_curated_record_does_not_break_the_document_view(client: Any) -> None:
    from app.core.config import get_settings

    pid = _project_with_texts(client, {"a.txt": ENGLISH}, name="Missing artifact")
    client.post(f"/api/projects/{pid}/curate", json={"engine": "native"})
    for path in (get_settings().storage_root / "projects" / pid / "curated").iterdir():
        path.unlink()
    doc = client.get(f"/api/projects/{pid}/documents").json()["items"][0]
    res = client.get(f"/api/documents/{doc['id']}")
    assert res.status_code == 200 and res.json()["cleaned_content"] is None


# --------------------------------------------------------------------------- #
# One active job per project, enforced by the database too
# --------------------------------------------------------------------------- #

def test_database_allows_only_one_active_job_per_project(client: Any) -> None:
    from app.database.session import session_scope
    from app.models import Job

    pid = _project_with_texts(client, {"a.txt": ENGLISH}, name="Race")
    with session_scope() as db:
        for _ in range(2):
            db.add(Job(project_id=pid, job_type="curate", status=JobStatus.QUEUED, config={},
                       config_hash="x", stages=[], result={}, app_version="test", message="race"))
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()


# --------------------------------------------------------------------------- #
# Worker subprocesses never outlive a failed job
# --------------------------------------------------------------------------- #

def test_worker_is_killed_when_the_event_handler_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workers = tmp_path / "workers"
    workers.mkdir()
    (workers / "slow_worker.py").write_text(textwrap.dedent("""
        import json, sys, time
        print(json.dumps({"event": "started"}), flush=True)
        time.sleep(60)
    """), encoding="utf-8")
    monkeypatch.setattr(env_mod, "WORKERS_DIR", workers)
    monkeypatch.setattr(env_mod.IsolatedEnvironment, "python", property(lambda self: Path(sys.executable)))

    spawned: list[subprocess.Popen[str]] = []
    real_popen = subprocess.Popen

    def recording_popen(*args: Any, **kwargs: Any) -> subprocess.Popen[str]:
        proc = real_popen(*args, **kwargs)
        spawned.append(proc)
        return proc

    monkeypatch.setattr(env_mod.subprocess, "Popen", recording_popen)

    def failing_handler(event: dict[str, Any]) -> None:
        raise RuntimeError("database is locked")

    started = time.monotonic()
    with pytest.raises(RuntimeError, match="database is locked"):
        env_mod.IsolatedEnvironment("test").run_worker("slow_worker.py", {}, on_event=failing_handler, timeout=120)
    assert time.monotonic() - started < 30
    assert spawned and spawned[0].poll() is not None  # the worker was stopped, not orphaned
