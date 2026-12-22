"""Integration layer tests.

* Protocol tests run everywhere: a fake worker (run with the current Python)
  exercises the isolated-environment subprocess protocol and failure handling.
* `docling` tests run the real Docling engine and are skipped unless
  backend/engines/docling is installed (python scripts/setup_engine.py docling).
"""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

from app.core.config import get_settings
from app.core.exceptions import ExtractionError
from app.integrations import docling_adapter as docling_mod
from app.integrations import environments
from app.integrations.base import IntegrationError
from app.integrations.docling_adapter import DoclingAdapter, DoclingFileJob, DoclingOptions
from app.integrations.environments import IsolatedEnvironment
from app.integrations.registry import all_framework_statuses
from app.schemas.pipeline import ExtractionOptions
from app.services.extraction.registry import resolve_engines, uses_docling
from tests import samples
from tests.conftest import REAL_ENGINES_DIR

REAL_DOCLING = (REAL_ENGINES_DIR / "docling" / ".venv").exists()
docling_only = pytest.mark.skipif(not REAL_DOCLING, reason="Docling engine not installed")


# --------------------------------------------------------------------------- #
# Engine resolution and status reporting
# --------------------------------------------------------------------------- #

def test_auto_engine_resolution() -> None:
    with_docling = resolve_engines(ExtractionOptions(), docling_available=True)
    assert (with_docling.pdf_engine, with_docling.docx_engine) == ("docling", "docling")
    without = resolve_engines(ExtractionOptions(), docling_available=False)
    assert (without.pdf_engine, without.docx_engine) == ("pymupdf", "python-docx")
    explicit = resolve_engines(ExtractionOptions(pdf_engine="pymupdf"), docling_available=True)
    assert explicit.pdf_engine == "pymupdf" and explicit.docx_engine == "docling"
    assert uses_docling("pdf", with_docling) and not uses_docling("csv", with_docling)


def test_explicit_docling_without_install_is_a_clear_error() -> None:
    with pytest.raises(ExtractionError, match="not installed"):
        resolve_engines(ExtractionOptions(pdf_engine="docling"), docling_available=False)


def test_missing_docling_reports_status_and_fallback() -> None:
    status = DoclingAdapter().status()  # test engines dir is empty
    assert not status.available and status.mode == "not-installed"
    assert "fall back" in (status.message or "")
    with pytest.raises(IntegrationError, match="setup_engine.py docling"):
        DoclingAdapter().require()


def test_registry_lists_planned_frameworks_without_claiming_integration() -> None:
    statuses = {s.name: s for s in all_framework_statuses(refresh=True)}
    assert {"docling", "native_parsers", "ibm_dpk", "hf_datasets", "synthetic_data_kit",
            "datatrove", "training_kits"} <= set(statuses)
    assert statuses["native_parsers"].available and statuses["native_parsers"].integrated
    # Phase 2: DPK is integrated; in the test env it is not installed and says so.
    dpk = statuses["ibm_dpk"]
    assert dpk.integrated and not dpk.available and "native engine" in (dpk.message or "")
    # Phase 3: Hugging Face Datasets runs in-process and is integrated.
    hf = statuses["hf_datasets"]
    assert hf.integrated and hf.available and hf.mode == "in-process"
    # Phase 4: the Synthetic Data Kit is integrated; in the test env it is not installed and says so.
    sdk = statuses["synthetic_data_kit"]
    assert sdk.integrated and not sdk.available and sdk.mode == "not-installed" and sdk.install_hint
    # Phase 6 was deferred: DataTrove stays planned, and says so.
    assert statuses["datatrove"].integrated is False and statuses["datatrove"].phase
    # Phase 7: kits are generated here; the trainers install where the kit runs.
    kits = statuses["training_kits"]
    assert kits.integrated and kits.available and kits.mode == "generated-kit" and "MLX LM" in (kits.version or "")


def test_integrations_endpoint(client: Any) -> None:
    data = client.get("/api/integrations").json()
    docling = next(f for f in data if f["name"] == "docling")
    assert docling["integrated"] is True and docling["install_hint"]


def test_process_with_explicit_docling_but_not_installed_is_rejected(client: Any, tmp_path: Path) -> None:
    pid = client.post("/api/projects", json={"name": "x", "training_objective": "cpt"}).json()["id"]
    pdf = samples.make_pdf(tmp_path / "a.pdf")
    client.post(f"/api/projects/{pid}/upload", files=[("files", ("a.pdf", pdf.read_bytes(), "application/pdf"))])
    response = client.post(f"/api/projects/{pid}/process", json={"extraction": {"pdf_engine": "docling"}})
    assert response.status_code == 422 and "not installed" in response.json()["detail"]
    job = client.post(f"/api/projects/{pid}/process", json={}).json()
    assert job["config"]["extraction"]["pdf_engine"] == "pymupdf"  # auto resolved & recorded
    assert job["stages"][1]["stats"]["frameworks"] == {"PyMuPDF": 1}


# --------------------------------------------------------------------------- #
# Isolated-environment worker protocol (fake worker, current interpreter)
# --------------------------------------------------------------------------- #

FAKE_WORKER = textwrap.dedent('''
    import json, sys
    from pathlib import Path
    req = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    def emit(e, **k): print(json.dumps({"event": e, **k}), flush=True)
    print("some library banner that is not JSON", flush=True)
    emit("loading")
    for i, f in enumerate(req["files"]):
        emit("file_start", file_id=f["file_id"])
        if f["format"] == "crash":
            sys.stderr.write("Fatal: simulated out-of-memory\\n"); sys.exit(3)
        if f["format"] == "bad":
            emit("file_done", file_id=f["file_id"], ok=False, error="cannot parse"); continue
        Path(f["output_path"]).write_text(json.dumps({"content": "hello " + f["file_id"], "metadata": {"page_start": 1}}) + "\\n", encoding="utf-8")
        emit("file_done", file_id=f["file_id"], ok=True, output_path=f["output_path"], units=1, warnings=["w"])
    emit("finished")
''')


@pytest.fixture
def fake_docling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DoclingAdapter:
    workers = tmp_path / "workers"
    workers.mkdir()
    (workers / "docling_worker.py").write_text(FAKE_WORKER, encoding="utf-8")
    monkeypatch.setattr(environments, "WORKERS_DIR", workers)
    monkeypatch.setattr(IsolatedEnvironment, "python", property(lambda self: Path(sys.executable)))
    adapter = DoclingAdapter()
    monkeypatch.setattr(adapter, "_probe", lambda: docling_mod.FrameworkStatus(
        name="docling", display_name="Docling", available=True, integrated=True,
        mode="isolated-env", version="test", details={"ocr_engines": ["rapidocr"]}))
    return adapter


def _jobs(tmp_path: Path, formats: list[str]) -> list[DoclingFileJob]:
    return [DoclingFileJob(f"f{i}", tmp_path / f"in{i}", tmp_path / "out" / f"f{i}.jsonl", fmt)
            for i, fmt in enumerate(formats)]


def test_worker_protocol_success_and_per_file_failure(fake_docling: DoclingAdapter, tmp_path: Path) -> None:
    events: list[str] = []
    results = fake_docling.convert_batch(
        _jobs(tmp_path, ["pdf", "bad", "docx"]), DoclingOptions(), lambda e: events.append(e["event"])
    )
    assert results["f0"].ok and results["f2"].ok and results["f0"].warnings == ["w"]
    assert not results["f1"].ok and results["f1"].error == "cannot parse"
    assert events[0] == "loading" and events[-1] == "finished"
    assert "hello f0" in results["f0"].output_path.read_text(encoding="utf-8")  # type: ignore[union-attr]


def test_worker_crash_keeps_finished_files(fake_docling: DoclingAdapter, tmp_path: Path) -> None:
    results = fake_docling.convert_batch(_jobs(tmp_path, ["pdf", "crash", "docx"]), DoclingOptions())
    assert results["f0"].ok
    assert not results["f1"].ok and "simulated out-of-memory" in (results["f1"].error or "")
    assert not results["f2"].ok and "exited with code 3" in (results["f2"].error or "")


def test_unavailable_ocr_engine_is_rejected(fake_docling: DoclingAdapter, tmp_path: Path) -> None:
    with pytest.raises(IntegrationError, match="easyocr"):
        fake_docling.convert_batch(_jobs(tmp_path, ["pdf"]), DoclingOptions(do_ocr=True, ocr_engine="easyocr"))


# --------------------------------------------------------------------------- #
# Real Docling (opt-in by installation)
# --------------------------------------------------------------------------- #

@pytest.fixture
def real_docling(monkeypatch: pytest.MonkeyPatch) -> DoclingAdapter:
    monkeypatch.setattr(get_settings(), "engines_dir", REAL_ENGINES_DIR)
    docling_mod.get_docling_adapter.cache_clear()
    yield docling_mod.get_docling_adapter()
    docling_mod.get_docling_adapter.cache_clear()


@docling_only
@pytest.mark.docling
def test_real_docling_status(real_docling: DoclingAdapter) -> None:
    status = real_docling.status(refresh=True)
    assert status.available and status.mode == "isolated-env" and status.version
    assert "rapidocr" in status.details["ocr_engines"]


@docling_only
@pytest.mark.docling
def test_real_docling_end_to_end(real_docling: DoclingAdapter, client: Any, tmp_path: Path) -> None:
    """Upload PDF + DOCX + CSV, process with auto engines, check provenance."""
    pid = client.post("/api/projects", json={"name": "Docling e2e", "training_objective": "cpt"}).json()["id"]
    paths = [samples.make_pdf(tmp_path / "s.pdf"), samples.make_docx(tmp_path / "s.docx")]
    (tmp_path / "s.csv").write_text(samples.CSV_TEXT, encoding="utf-8")
    paths.append(tmp_path / "s.csv")
    upload = client.post(f"/api/projects/{pid}/upload",
                         files=[("files", (p.name, p.read_bytes(), "application/octet-stream")) for p in paths]).json()
    assert len(upload["accepted"]) == 3

    # Table-structure recovery off: keeps the test fast on CPU and independent of the
    # TableFormer model download (DOCX tables need no model and are still checked).
    job = client.post(f"/api/projects/{pid}/process", json={"extraction": {"extract_tables": False}}).json()
    assert job["status"] == "completed", job
    assert job["config"]["extraction"]["pdf_engine"] == "docling"
    assert job["config"]["engines"]["extraction"]["docling"] == real_docling.status().version
    assert job["stages"][1]["stats"]["frameworks"] == {"Docling": 2, "pandas": 1}

    docs = client.get(f"/api/projects/{pid}/documents", params={"limit": 50}).json()["items"]
    pdf = next(d for d in docs if d["format"] == "pdf")
    detail = client.get(f"/api/documents/{pdf['id']}").json()
    assert samples.PDF_PAGE_1 in detail["content"] and samples.PDF_PAGE_2 in detail["content"]
    assert detail["page_start"] == 1 and detail["page_end"] == 2
    page2 = detail["full_metadata"]["pages"][1]
    assert detail["content"][page2["start"]:page2["end"]] == samples.PDF_PAGE_2
    assert detail["provenance"]["extractor"] == "docling"
    assert detail["provenance"]["extractor_version"] == real_docling.status().version
    assert detail["full_metadata"]["source_type"] == "uploaded_document"

    docx = client.get(f"/api/documents/{next(d for d in docs if d['format'] == 'docx')['id']}").json()
    assert "Introduction" in docx["content"] and "| S3" in docx["content"]  # heading + table kept
    assert any(h["text"] == "Introduction" for h in docx["full_metadata"]["headings"])

    files = client.get(f"/api/projects/{pid}/files").json()
    assert all(f["status"] == "extracted" for f in files)
    assert not list((get_settings().tmp_dir).glob("docling-*"))  # temp output cleaned up


@docling_only
@pytest.mark.docling
def test_real_docling_corrupted_pdf_fails_cleanly(real_docling: DoclingAdapter, tmp_path: Path) -> None:
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"%PDF-1.7\n garbage that is not a pdf")
    good = samples.make_pdf(tmp_path / "good.pdf")
    results = real_docling.convert_batch(
        [DoclingFileJob("bad", bad, tmp_path / "o" / "bad.jsonl", "pdf"),
         DoclingFileJob("good", good, tmp_path / "o" / "good.jsonl", "pdf")],
        DoclingOptions(do_table_structure=False),
    )
    assert not results["bad"].ok and results["bad"].error
    assert results["good"].ok and results["good"].units == 1
