"""Docling adapter (document extraction for PDF and DOCX).

Docling and its PyTorch models run in the isolated `docling` environment via
`workers/docling_worker.py`; one worker process converts a whole batch so the
models load once per job, and its memory is released when the job ends.

The worker writes Docling output already mapped to CorpusForge's neutral unit
shape ({content, metadata, title} per line), so no Docling-specific types
cross into the application."""

from __future__ import annotations

import logging
import shutil
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from app.core.config import get_settings
from app.integrations.base import FrameworkAdapter, FrameworkStatus, IntegrationError
from app.integrations.environments import IsolatedEnvironment

logger = logging.getLogger(__name__)

SUPPORTED_FORMATS = ("pdf", "docx")
_PROBE_PACKAGES = ["docling", "docling-core", "torch", "rapidocr", "onnxruntime", "easyocr", "tesserocr"]


class DoclingOptions(BaseModel):
    do_ocr: bool = False
    ocr_engine: Literal["rapidocr", "easyocr", "tesseract"] = "rapidocr"
    ocr_languages: list[str] = []
    force_full_page_ocr: bool = False
    do_table_structure: bool = True
    table_mode: Literal["accurate", "fast"] = "accurate"
    document_timeout: float | None = None
    max_document_chars: int = 1_000_000
    num_threads: int = 4
    # auto: the Apple GPU (MPS) on Apple Silicon Macs, CUDA on NVIDIA, else the CPU.
    device: Literal["auto", "cpu", "mps", "cuda"] = "auto"


@dataclass
class DoclingFileJob:
    file_id: str
    input_path: Path
    output_path: Path
    format: str


@dataclass
class DoclingFileResult:
    file_id: str
    ok: bool
    output_path: Path | None = None
    error: str | None = None
    status: str | None = None
    units: int = 0
    page_count: int | None = None
    seconds: float | None = None
    warnings: list[str] = field(default_factory=list)


ProgressHandler = Callable[[dict[str, Any]], None]


class DoclingAdapter(FrameworkAdapter):
    name = "docling"
    display_name = "Docling"
    docs_url = "https://github.com/docling-project/docling"
    stages = ("extraction",)

    def __init__(self) -> None:
        super().__init__()
        self.env = IsolatedEnvironment("docling")
        # One Docling process at a time: each loads PyTorch + layout/table
        # models (GBs of RAM); concurrent jobs queue here instead of
        # exhausting memory on small machines.
        self._run_lock = threading.Lock()

    def _probe(self) -> FrameworkStatus:
        base = dict(
            name=self.name, display_name=self.display_name, integrated=True,
            stages=list(self.stages), docs_url=self.docs_url,
            install_hint="python scripts/setup_engine.py docling --prefetch-models",
        )
        if not self.env.exists():
            return FrameworkStatus(
                **base, available=False, mode="not-installed",
                message="The isolated Docling environment is not installed. "
                "PDF and DOCX fall back to PyMuPDF / python-docx.",
            )
        try:
            versions = self.env.package_versions(_PROBE_PACKAGES)
        except Exception as exc:
            return FrameworkStatus(
                **base, available=False, mode="isolated-env",
                message=f"The Docling environment exists but could not be inspected: {exc}",
            )
        if not versions.get("docling"):
            return FrameworkStatus(
                **base, available=False, mode="isolated-env",
                message="The Docling environment exists but the 'docling' package is missing.",
            )
        ocr_engines = [e for e in ("rapidocr", "easyocr") if versions.get(e)]
        if versions.get("tesserocr") or shutil.which("tesseract"):
            ocr_engines.append("tesseract")
        artifacts = get_settings().docling_artifacts_path
        models_ready = artifacts.is_dir() and any(artifacts.iterdir())
        message = ("Converts PDF and DOCX with layout analysis, reading order, table structure "
                   "and optional OCR. Runs locally on CPU.")
        if not models_ready:
            message += (" Models are not prefetched: the first PDF job downloads ~0.5 GB "
                        "(run `python scripts/setup_engine.py docling --prefetch-models`).")
        return FrameworkStatus(
            **base, available=True, mode="isolated-env", version=versions["docling"],
            message=message,
            details={
                "models_prefetched": models_ready,
                "artifacts_path": str(artifacts) if models_ready else None,
                "formats": list(SUPPORTED_FORMATS),
                "packages": versions,
                "ocr_engines": ocr_engines,
                "python": str(self.env.python),
            },
        )

    def convert_batch(
        self,
        files: list[DoclingFileJob],
        options: DoclingOptions,
        on_progress: ProgressHandler | None = None,
    ) -> dict[str, DoclingFileResult]:
        """Convert files in one worker process. Never raises for per-file
        problems: each file gets an ok/error result. If the worker itself dies,
        files it already finished keep their results and the rest fail."""
        status = self.require()
        if options.do_ocr and options.ocr_engine not in status.details.get("ocr_engines", []):
            raise IntegrationError(
                f"OCR engine '{options.ocr_engine}' is not available in the Docling environment "
                f"(available: {', '.join(status.details.get('ocr_engines', [])) or 'none'})."
            )
        for job in files:
            job.output_path.parent.mkdir(parents=True, exist_ok=True)

        results: dict[str, DoclingFileResult] = {}
        fatal: list[str] = []

        def handle(event: dict[str, Any]) -> None:
            if event.get("event") == "fatal":
                fatal.append(str(event.get("error")))
            if event.get("event") == "file_done":
                fid = event["file_id"]
                ok = bool(event.get("ok"))
                results[fid] = DoclingFileResult(
                    file_id=fid,
                    ok=ok,
                    output_path=Path(event["output_path"]) if ok else None,
                    error=event.get("error"),
                    status=event.get("status"),
                    units=int(event.get("units", 0)),
                    page_count=event.get("page_count"),
                    seconds=event.get("seconds"),
                    warnings=list(event.get("warnings", [])),
                )
            if on_progress is not None:
                on_progress(event)

        settings = get_settings()
        request = {
            "files": [
                {"file_id": j.file_id, "input_path": str(j.input_path),
                 "output_path": str(j.output_path), "format": j.format}
                for j in files
            ],
            "options": options.model_dump(),
        }
        threads = str(options.num_threads)
        env = {
            "OMP_NUM_THREADS": threads,
            "DOCLING_NUM_THREADS": threads,
            "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
        }
        artifacts = settings.docling_artifacts_path
        if artifacts.is_dir() and any(artifacts.iterdir()):
            env["DOCLING_ARTIFACTS_PATH"] = str(artifacts)
        if on_progress is not None and self._run_lock.locked():
            on_progress({"event": "waiting"})
        try:
            with self._run_lock:
                self.env.run_worker(
                    "docling_worker.py",
                    request,
                    on_event=handle,
                    timeout=settings.docling_timeout_seconds,
                    extra_env=env,
                )
        except IntegrationError as exc:
            reason = fatal[0] if fatal else exc.message
            logger.error("Docling worker failed: %s", reason)
            for job in files:
                results.setdefault(
                    job.file_id,
                    DoclingFileResult(job.file_id, ok=False, error=f"Docling worker failed: {reason}"),
                )
        for job in files:
            results.setdefault(
                job.file_id,
                DoclingFileResult(job.file_id, ok=False, error="Docling did not report a result for this file."),
            )
        return results


@lru_cache
def get_docling_adapter() -> DoclingAdapter:
    return DoclingAdapter()
