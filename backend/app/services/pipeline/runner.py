"""Processing pipeline orchestration (Phase 1: validation -> extraction).

Each stage is an independent module; this runner wires them together, records
per-stage status/stats and isolates failures per file so one corrupted file
never sinks the whole job."""

from __future__ import annotations

import functools
import logging
import shutil
import threading
from collections import Counter
from contextlib import ExitStack
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.enums import ACTIVE_JOB_STATUSES, FileStatus, JobStatus, StageStatus
from app.core.exceptions import ConflictError, CorpusForgeError, JobCancelled, NotFoundError, ValidationFailed
from app.database.session import session_scope
from app.models import Job, Project, SourceFile
from app.schemas.pipeline import ExtractionOptions, ProcessRequest
from app.integrations.docling_adapter import (
    DoclingFileJob,
    DoclingFileResult,
    DoclingOptions,
    get_docling_adapter,
)
from app.services.extraction.docling_units import DoclingUnitsExtractor
from app.services.extraction.registry import FRAMEWORK_LABELS, resolve_engines, uses_docling
from app.services.extraction.service import extract_source_file, remove_stale_extraction_artifacts
from app.services.pipeline.tracker import PROCESS_STAGES, JobTracker, build_stages
from app.services.storage import StorageBackend, get_storage
from app.utils.hashing import sha256_file, stable_hash
from app.utils.ids import utcnow
from app.workers.job_queue import get_job_queue

logger = logging.getLogger(__name__)


# Job creation is check-then-insert; this lock serialises it within the server
# process, and a partial unique index on jobs (see init_db) backs it up.
_JOB_CREATION_LOCK = threading.Lock()


def serialized_job_creation(create):
    @functools.wraps(create)
    def wrapper(*args, **kwargs):
        with _JOB_CREATION_LOCK:
            return create(*args, **kwargs)

    return wrapper


def commit_new_job(db: Session, job: Job) -> None:
    db.add(job)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError("Another job was started for this project at the same moment.") from exc


def ensure_no_active_job(db: Session, project_id: str) -> None:
    """One job per project at a time: extraction and curation both rewrite
    the project's documents and must never interleave."""
    active = db.scalar(select(Job).where(Job.project_id == project_id, Job.status.in_(ACTIVE_JOB_STATUSES)))
    if active is not None:
        raise ConflictError(f"A {active.job_type} job ({active.id}) is already running for this project.")


@serialized_job_creation
def create_process_job(db: Session, project: Project, request: ProcessRequest) -> Job:
    ensure_no_active_job(db, project.id)

    query = select(SourceFile).where(SourceFile.project_id == project.id)
    if request.file_ids:
        query = query.where(SourceFile.id.in_(request.file_ids))
    elif not request.reprocess:
        query = query.where(SourceFile.status.in_([FileStatus.UPLOADED, FileStatus.FAILED]))
    files = list(db.scalars(query.order_by(SourceFile.uploaded_at, SourceFile.id)))

    if request.file_ids:
        missing = set(request.file_ids) - {f.id for f in files}
        if missing:
            raise NotFoundError(f"File(s) not found in this project: {', '.join(sorted(missing))}.")
    if not files:
        raise ValidationFailed(
            "No files are waiting to be processed. Upload files, or enable 're-process' "
            "to re-run extraction on files that were already extracted."
        )

    settings = get_settings()
    docling_status = get_docling_adapter().status()
    extraction = resolve_engines(request.extraction, docling_status.available)
    needs_docling = any(uses_docling(f.format, extraction) for f in files)
    config: dict[str, Any] = {
        "pipeline_version": settings.app_version,
        "stages": [name for name, _ in PROCESS_STAGES],
        "file_ids": [f.id for f in files],
        "reprocess": request.reprocess,
        "extraction": extraction.model_dump(mode="json"),
        "engines": {
            "extraction": {
                "docling": docling_status.version if needs_docling else None,
                "pdf": extraction.pdf_engine,
                "docx": extraction.docx_engine,
            }
        },
    }
    job = Job(
        project_id=project.id,
        job_type="process",
        status=JobStatus.QUEUED,
        config=config,
        config_hash=stable_hash(config),
        stages=build_stages(),
        result={},
        app_version=settings.app_version,
        message=f"Queued {len(files)} file(s) for processing.",
    )
    commit_new_job(db, job)
    get_job_queue().submit(run_process_job, job.id)
    return job


def run_process_job(job_id: str) -> None:
    storage = get_storage()
    with session_scope() as db:
        job = db.get(Job, job_id)
        if job is None:
            logger.error("Job %s not found", job_id)
            return
        tracker = JobTracker(db, job)
        try:
            _execute(db, job, tracker, storage)
        except Exception as exc:
            if isinstance(exc, JobCancelled):
                logger.info("Job %s cancelled", job_id)
            else:
                logger.exception("Job %s failed", job_id)
            db.rollback()
            job = db.get(Job, job_id)
            if job is not None:
                # Files this job left mid-processing would otherwise stay PROCESSING
                # (and be skipped by the default /process) until a restart.
                for source in db.scalars(select(SourceFile).where(
                    SourceFile.id.in_(job.config.get("file_ids", [])),
                    SourceFile.status == FileStatus.PROCESSING,
                )):
                    source.status = FileStatus.FAILED
                    source.error = ("Processing was cancelled. Run processing again." if isinstance(exc, JobCancelled)
                                    else "Processing stopped because the job failed. Run processing again.")
                JobTracker(db, job).fail(_failure_message(exc))
        finally:
            shutil.rmtree(get_settings().tmp_dir / f"docling-{job_id}", ignore_errors=True)


def _execute(db: Session, job: Job, tracker: JobTracker, storage: StorageBackend) -> None:
    tracker.start()
    options = ExtractionOptions.model_validate(job.config["extraction"])
    file_ids: list[str] = job.config["file_ids"]
    files = list(db.scalars(select(SourceFile).where(SourceFile.id.in_(file_ids))))
    files.sort(key=lambda f: file_ids.index(f.id))

    # --- Stage 1: integrity validation of the stored raw files -------------
    tracker.start_stage("validation", f"Verifying {len(files)} stored file(s)")
    valid: list[SourceFile] = []
    for source in files:
        problem = _verify_integrity(storage, source)
        if problem:
            source.status = FileStatus.FAILED
            source.error = problem
        else:
            valid.append(source)
    db.commit()
    failed_validation = len(files) - len(valid)
    tracker.finish_stage(
        "validation",
        StageStatus.COMPLETED if not failed_validation else
        (StageStatus.COMPLETED_WITH_ERRORS if valid else StageStatus.FAILED),
        f"{len(valid)} of {len(files)} file(s) passed integrity checks",
        {"checked": len(files), "passed": len(valid), "failed": failed_validation},
    )
    tracker.progress(0.05)
    if not valid:
        tracker.fail("No files passed validation.")
        return

    # --- Stage 2: extraction -------------------------------------------------
    tracker.start_stage("extraction", f"Extracting {len(valid)} file(s)")
    succeeded = 0
    failed = 0
    total_docs = 0
    total_chars = 0
    languages: Counter[str] = Counter()
    per_file: list[dict[str, Any]] = []

    frameworks: Counter[str] = Counter()

    # Docling handles PDF/DOCX as one batch (models load once per job).
    docling_files = [s for s in valid if uses_docling(s.format, options)]
    docling_results: dict[str, DoclingFileResult] = {}
    docling_version = (job.config.get("engines", {}).get("extraction", {}) or {}).get("docling")
    # Progress budget: 5% validation, then Docling's share, then native/indexing.
    docling_share = 0.85 * len(docling_files) / len(valid)
    if docling_files:
        docling_results = _run_docling(
            db, job, tracker, storage, docling_files, options, progress_span=(0.05, 0.05 + docling_share)
        )
    native_start = 0.05 + docling_share

    for index, source in enumerate(valid):
        tracker.progress(
            native_start + (1 - native_start) * index / len(valid),
            f"Extracting {source.original_filename}",
        )
        source.status = FileStatus.PROCESSING
        db.commit()
        try:
            prepared = (
                DoclingUnitsExtractor(options, docling_results[source.id], docling_version)
                if source.id in docling_results else None
            )
            result = extract_source_file(
                db, source, options, storage=storage, job_id=job.id,
                config_hash=job.config_hash, extractor=prepared,
            )
            frameworks[FRAMEWORK_LABELS.get(result.extractor, result.extractor)] += 1
            source.status = FileStatus.EXTRACTED
            source.error = None
            source.document_count = result.document_count
            source.processed_at = utcnow()
            info = dict(source.extraction_info or {})
            info.update(result.as_info(), job_id=job.id, config_hash=job.config_hash)
            source.extraction_info = info
            db.commit()
            remove_stale_extraction_artifacts(db, storage, source)
            succeeded += 1
            total_docs += result.document_count
            total_chars += result.total_chars
            languages.update(result.languages)
            per_file.append({"file_id": source.id, "filename": source.original_filename,
                             "status": "extracted", "documents": result.document_count,
                             "warnings": len(result.warnings)})
        except Exception as exc:
            db.rollback()
            message = (
                exc.message if isinstance(exc, CorpusForgeError)
                else f"Unexpected extraction error ({type(exc).__name__}: {exc})"
            )
            if not isinstance(exc, CorpusForgeError):
                logger.exception("Extraction crashed for %s", source.id)
            source = db.get(SourceFile, source.id)  # type: ignore[assignment]
            source.status = FileStatus.FAILED
            source.error = message
            source.processed_at = utcnow()
            db.commit()
            remove_stale_extraction_artifacts(db, storage, source)  # drops this run's partial output
            failed += 1
            per_file.append({"file_id": source.id, "filename": source.original_filename,
                             "status": "failed", "error": message})


    stats = {
        "files_succeeded": succeeded,
        "files_failed": failed,
        "documents": total_docs,
        "total_chars": total_chars,
        "languages": dict(languages.most_common()),
        "frameworks": dict(frameworks.most_common()),
    }
    if succeeded and not failed:
        stage_status = StageStatus.COMPLETED
    elif succeeded:
        stage_status = StageStatus.COMPLETED_WITH_ERRORS
    else:
        stage_status = StageStatus.FAILED
    tracker.finish_stage(
        "extraction", stage_status,
        f"Extracted {total_docs} document(s) from {succeeded} file(s); {failed} failed", stats,
    )

    all_failed = failed + failed_validation
    if succeeded == 0:
        tracker.fail(f"All {all_failed} file(s) failed. See per-file errors.")
        job.result = {**stats, "files": per_file}
        db.commit()
        return
    tracker.complete(
        JobStatus.COMPLETED if all_failed == 0 else JobStatus.COMPLETED_WITH_ERRORS,
        f"Extracted {total_docs} document(s) from {succeeded} file(s)"
        + (f"; {all_failed} file(s) failed" if all_failed else ""),
        {**stats, "files": per_file},
    )


def _run_docling(
    db: Session,
    job: Job,
    tracker: JobTracker,
    storage: StorageBackend,
    files: list[SourceFile],
    options: ExtractionOptions,
    progress_span: tuple[float, float],
) -> dict[str, DoclingFileResult]:
    """Convert all Docling-routed files in one isolated worker process."""
    adapter = get_docling_adapter()
    settings = get_settings()
    ocr_engine = options.ocr_engine
    if ocr_engine == "auto":
        available = adapter.status().details.get("ocr_engines", [])
        ocr_engine = available[0] if available else "rapidocr"
    docling_options = DoclingOptions(
        do_ocr=options.enable_ocr,
        ocr_engine=ocr_engine,  # type: ignore[arg-type]
        ocr_languages=[lang for lang in options.ocr_language.split("+") if lang] if ocr_engine == "tesseract" else [],
        do_table_structure=options.extract_tables,
        table_mode=options.docling_table_mode,
        document_timeout=options.docling_document_timeout,
        max_document_chars=options.max_document_chars,
        num_threads=settings.docling_num_threads,
        device=settings.docling_device,
    )
    out_dir = settings.tmp_dir / f"docling-{job.id}"
    jobs: list[DoclingFileJob] = []
    with ExitStack() as stack:
        for source in files:
            raw_path = stack.enter_context(storage.local_path(source.storage_key))
            jobs.append(DoclingFileJob(source.id, raw_path, out_dir / f"{source.id}.jsonl", source.format))
        return _convert(adapter, jobs, docling_options, files, tracker, progress_span)


def _convert(
    adapter: Any,
    jobs: list[DoclingFileJob],
    docling_options: DoclingOptions,
    files: list[SourceFile],
    tracker: JobTracker,
    progress_span: tuple[float, float],
) -> dict[str, DoclingFileResult]:
    names = {s.id: s.original_filename for s in files}
    done = 0

    start, end = progress_span

    def on_progress(event: dict[str, Any]) -> None:
        nonlocal done
        kind = event.get("event")
        if kind == "waiting":
            tracker.progress(start, "Docling: waiting for another job to finish")
        elif kind == "loading":
            tracker.progress(start, "Docling: loading models (first run downloads them)")
        elif kind == "file_start":
            tracker.progress(
                start + (end - start) * done / len(files),
                f"Docling: converting {names.get(event.get('file_id', ''), 'file')} "
                f"({done + 1}/{len(files)})",
            )
        elif kind == "file_done":
            done += 1

    tracker.progress(start, f"Docling: converting {len(files)} file(s)")
    try:
        return adapter.convert_batch(jobs, docling_options, on_progress)
    except JobCancelled:
        raise  # not a Docling problem: stop the job
    except Exception as exc:  # adapter unavailable / misconfigured
        message = getattr(exc, "message", str(exc))
        return {s.id: DoclingFileResult(s.id, ok=False, error=message) for s in files}


def _verify_integrity(storage: StorageBackend, source: SourceFile) -> str | None:
    try:
        if not storage.exists(source.storage_key):
            return "Stored raw file is missing."
        with storage.local_path(source.storage_key) as path:
            if path.stat().st_size != source.size_bytes:
                return "Stored raw file size does not match the upload record."
            if sha256_file(path) != source.sha256:
                return "Stored raw file checksum does not match the upload record (file was modified)."
    except Exception as exc:
        return f"Could not verify stored file ({exc})."
    return None


def _failure_message(exc: Exception) -> str:
    if isinstance(exc, JobCancelled):
        return "Cancelled. Files finished before the cancel keep their results."
    if isinstance(exc, CorpusForgeError):
        return exc.message
    return f"Unexpected error: {type(exc).__name__}: {exc}"


def recover_interrupted_jobs() -> None:
    """On startup, jobs that were running when the server stopped can't resume."""
    with session_scope() as db:
        for job in db.scalars(select(Job).where(Job.status.in_(ACTIVE_JOB_STATUSES))):
            JobTracker(db, job).fail("Interrupted by a server restart. Start it again.")
        for source in db.scalars(select(SourceFile).where(SourceFile.status == FileStatus.PROCESSING)):
            source.status = FileStatus.FAILED
            source.error = "Processing was interrupted by a server restart. Run processing again."
    _sweep_stale_temp_files()


def _sweep_stale_temp_files() -> None:
    """On startup nothing is running, so work folders and half-written files
    left behind by a crash or a killed server can go."""
    settings = get_settings()
    removed = 0
    if settings.tmp_dir.is_dir():
        for path in settings.tmp_dir.iterdir():
            if path.is_dir() and path.name.startswith(("curate-", "dataset-", "docling-", "dpk-", "synthetic-", "trainkit-")):
                shutil.rmtree(path, ignore_errors=True)
                removed += 1
            elif path.is_file() and path.suffix in (".json", ".tmp", ".part", ".upload"):
                path.unlink(missing_ok=True)
                removed += 1
    if settings.storage_root.is_dir():
        for path in settings.storage_root.rglob(".*.tmp"):
            path.unlink(missing_ok=True)
            removed += 1
    if removed:
        logger.info("Removed %d stale temporary file(s)/folder(s)", removed)
