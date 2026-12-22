"""Dataset build jobs (Phase 3): transformation -> dataset validation -> export.

Reads the documents kept by the latest curation run (cleaned text and the
original structured record) or, if asked, every extracted document; formats
them for the requested training format; splits, validates and writes them
with Hugging Face Datasets; and stores the export folder plus a zip."""

from __future__ import annotations

import json
import logging
import re
import shutil
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import datasets
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.enums import JobStatus, StageStatus
from app.core.exceptions import CorpusForgeError, ValidationFailed
from app.models import DatasetExport, Document, DocumentCuration, Job, Project, SourceFile, SyntheticPair
from app.schemas.dataset import DPO_FORMATS, EVAL_FORMATS, FORMAT_LABELS, DatasetRequest
from app.services.curation.runner import _RecordReader
from app.services.datasets.building import Splits, split_rows, validate_and_export, zip_folder
from app.services.datasets.formatting import SKIP_LABELS, FormatResult, format_document, format_synthetic_pair
from app.services.pipeline.runner import commit_new_job, ensure_no_active_job, serialized_job_creation
from app.services.pipeline.tracker import JobTracker, build_stages
from app.services.storage import StorageBackend, get_storage
from app.utils.hashing import stable_hash
from app.utils.ids import new_id
from app.workers.job_queue import get_job_queue

logger = logging.getLogger(__name__)

DATASET_STAGES: list[tuple[str, str]] = [
    ("transformation", "Transformation"),
    ("dataset_validation", "Dataset validation"),
    ("export", "Export"),
]


def dataset_prefix(project_id: str, dataset_id: str) -> str:
    return f"projects/{project_id}/datasets/{dataset_id}/"


def _applied_curation_job(db: Session, project_id: str) -> str | None:
    return db.scalar(select(DocumentCuration.job_id).where(DocumentCuration.project_id == project_id).limit(1))


def _approved_pairs(db: Session, project_id: str, preference_only: bool = False) -> int:
    stmt = select(func.count()).select_from(SyntheticPair).where(
        SyntheticPair.project_id == project_id, SyntheticPair.status == "approved")
    if preference_only:
        stmt = stmt.where(SyntheticPair.original_answer.is_not(None))
    return db.scalar(stmt) or 0


def held_out(db: Session, project_id: str) -> tuple[set[str], set[str]]:
    """Documents and synthetic pairs used by this project's evaluation sets.

    Documents are matched by their source file's SHA-256 and position in it, not
    only by id: re-extracting or re-uploading a file creates new document ids, and
    its evaluation items must stay out of training anyway. Pair ids survive
    re-processing, so they are matched directly."""
    docs: set[str] = set()
    pairs: set[str] = set()
    sources: set[tuple[str, int]] = set()
    for report in db.scalars(select(DatasetExport.report).where(
            DatasetExport.project_id == project_id, DatasetExport.format.in_(EVAL_FORMATS))):
        held = (report or {}).get("held_out", {})
        docs.update(held.get("document_ids", []))
        pairs.update(held.get("pair_ids", []))
        sources.update((sha, seq) for sha, seq in held.get("sources", []))
    if sources:
        for doc_id, sha, seq in db.execute(
                select(Document.id, SourceFile.sha256, Document.sequence)
                .join(SourceFile, Document.source_file_id == SourceFile.id)
                .where(Document.project_id == project_id)):
            if (sha, seq) in sources:
                docs.add(doc_id)
    return docs, pairs


def _held_sources(db: Session, document_ids: set[str]) -> list[list[Any]]:
    """[sha256, sequence] of each document, the identity that survives re-extraction."""
    if not document_ids:
        return []
    ids, found = sorted(document_ids), []
    for start in range(0, len(ids), 500):  # stay under SQLite's bound-parameter limit
        found += db.execute(select(SourceFile.sha256, Document.sequence)
                            .join(SourceFile, Document.source_file_id == SourceFile.id)
                            .where(Document.id.in_(ids[start:start + 500]))).all()
    return sorted([sha, seq] for sha, seq in found)


def _source_label(request: DatasetRequest) -> str:
    docs = ("documents kept by curation (cleaned)" if request.source == "curated"
            else "all extracted documents (not curated)")
    if request.synthetic == "only":
        return "approved synthetic pairs only"
    if request.synthetic == "include":
        return f"{docs}, plus approved synthetic pairs"
    return docs


@serialized_job_creation
def create_dataset_job(db: Session, project: Project, request: DatasetRequest) -> Job:
    ensure_no_active_job(db, project.id)
    preference = request.format in DPO_FORMATS
    pairs = _approved_pairs(db, project.id, preference) if request.synthetic != "none" else 0
    if request.synthetic != "none" and not pairs:
        raise ValidationFailed(
            "No approved synthetic pairs with a correction yet. A preference pair needs a real preference: edit a "
            "model answer in the review queue (your edit becomes 'chosen', the original 'rejected') and approve it."
            if preference else
            "No approved synthetic pairs yet. Generate pairs and approve some in the review queue, or leave "
            "synthetic pairs out.")
    if request.synthetic == "only":
        count = 0
    elif request.source == "curated":
        count = db.scalar(select(func.count()).select_from(DocumentCuration).where(
            DocumentCuration.project_id == project.id, DocumentCuration.status == "kept"))
        if not count:
            raise ValidationFailed(
                "No curated documents to build from. Run curation first, or build from extracted documents."
            )
    else:
        count = db.scalar(select(func.count(Document.id)).where(Document.project_id == project.id))
        if not count:
            raise ValidationFailed("This project has no extracted documents yet. Run extraction first.")

    settings = get_settings()
    config = {
        "dataset": request.model_dump(mode="json"),
        "document_count": count,
        "synthetic_pairs": pairs,
        "curation_job_id": _applied_curation_job(db, project.id) if request.source == "curated" else None,
        "engines": {"datasets": datasets.__version__},
    }
    job = Job(
        project_id=project.id,
        job_type="dataset",
        status=JobStatus.QUEUED,
        config=config,
        config_hash=stable_hash(config),
        stages=build_stages(DATASET_STAGES),
        result={},
        app_version=settings.app_version,
        message=f"Queued dataset '{request.name}' from "
        + (f"{count} document(s)" if request.synthetic != "only" else "")
        + (" and " if request.synthetic == "include" else "")
        + (f"{pairs} approved synthetic pair(s)" if pairs else "") + ".",
    )
    commit_new_job(db, job)
    get_job_queue().submit(run_dataset_job, job.id)
    return job


def run_dataset_job(job_id: str) -> None:
    from app.database.session import session_scope

    storage = get_storage()
    with session_scope() as db:
        job = db.get(Job, job_id)
        if job is None:
            logger.error("Job %s not found", job_id)
            return
        work = get_settings().tmp_dir / f"dataset-{job.id}"
        try:
            _execute(db, job, JobTracker(db, job), storage, work)
        except Exception as exc:
            if isinstance(exc, CorpusForgeError):
                logger.warning("Dataset job %s failed: %s", job_id, exc.message)
            else:
                logger.exception("Dataset job %s failed", job_id)
            db.rollback()
            job = db.get(Job, job_id)
            if job is not None:
                message = getattr(exc, "message", None) or f"Unexpected error: {type(exc).__name__}: {exc}"
                JobTracker(db, job).fail(message)
        finally:
            shutil.rmtree(work, ignore_errors=True)


def _source_rows(db: Session, project_id: str, source: str) -> list[Any]:
    """(document_id, source filename, storage_key, offset, length) in a stable order."""
    order = (SourceFile.uploaded_at, Document.source_file_id, Document.sequence)
    if source == "curated":
        stmt = (
            select(Document.id, SourceFile.original_filename, DocumentCuration.storage_key,
                   DocumentCuration.byte_offset, DocumentCuration.byte_length)
            .join(DocumentCuration, DocumentCuration.document_id == Document.id)
            .join(SourceFile, SourceFile.id == Document.source_file_id)
            .where(Document.project_id == project_id, DocumentCuration.status == "kept")
        )
    else:
        stmt = (
            select(Document.id, SourceFile.original_filename, Document.storage_key,
                   Document.byte_offset, Document.byte_length)
            .join(SourceFile, SourceFile.id == Document.source_file_id)
            .where(Document.project_id == project_id)
        )
    return list(db.execute(stmt.order_by(*order)).all())


def _skip_summary(skipped: dict[str, int]) -> str:
    return "; ".join(f"{n} × {SKIP_LABELS.get(reason, reason)}" for reason, n in Counter(skipped).most_common())


def _execute(db: Session, job: Job, tracker: JobTracker, storage: StorageBackend, work: Path) -> None:
    tracker.start()
    request = DatasetRequest.model_validate(job.config["dataset"])
    project = db.get(Project, job.project_id)
    work.mkdir(parents=True, exist_ok=True)

    # --- Transformation ------------------------------------------------------
    tracker.start_stage("transformation", f"Formatting documents as {FORMAT_LABELS[request.format]}")
    rows = _source_rows(db, job.project_id, request.source) if request.synthetic != "only" else []
    if not rows and request.synthetic == "none":
        raise ValidationFailed("There are no documents to build from (they may have been re-extracted or re-curated).")
    is_eval = request.format in EVAL_FORMATS
    held_docs, held_pairs = held_out(db, job.project_id) if request.exclude_held_out and not is_eval else (set(), set())
    result = FormatResult()
    if held_docs:
        kept_rows = [r for r in rows if r[0] not in held_docs]
        for _ in range(len(rows) - len(kept_rows)):
            result.skip("held_out")
        rows = kept_rows
    with ExitStack() as stack:
        reader = _RecordReader(storage, stack)
        for index, (doc_id, filename, key, offset, length) in enumerate(rows):
            if index % 200 == 0:
                tracker.progress(0.6 * index / len(rows), f"Formatting document {index + 1} of {len(rows)}")
            record = reader.read(key, offset, length)
            format_document(doc_id, filename, record.content, record.metadata, request, result)
    synthetic_rows = 0
    if request.synthetic != "none":
        tracker.progress(0.6, "Adding approved synthetic pairs")
        before = len(result.rows)
        for pair in db.scalars(select(SyntheticPair).where(
                SyntheticPair.project_id == job.project_id, SyntheticPair.status == "approved")
                .order_by(SyntheticPair.created_at, SyntheticPair.id)):
            if pair.id in held_pairs or (pair.document_id and pair.document_id in held_docs):
                result.skip("held_out")
                continue
            format_synthetic_pair(pair.id, pair.document_id, pair.source_file or "synthetic", pair.kind,
                                  pair.question, pair.answer, pair.reasoning, request, result,
                                  original_answer=pair.original_answer, original_reasoning=pair.original_reasoning)
        synthetic_rows = len(result.rows) - before

    if request.dedupe_rows:
        seen: set[str] = set()
        unique = []
        for row in result.rows:
            fingerprint = json.dumps(row.data, sort_keys=True, ensure_ascii=False)
            if fingerprint in seen:
                result.skip("duplicate_row")
                continue
            seen.add(fingerprint)
            unique.append(row)
        result.rows = unique

    if not result.rows:
        raise ValidationFailed(
            f"No training rows could be made from {len(rows)} document(s)"
            + (" and the approved synthetic pairs" if request.synthetic != "none" else "")
            + f": {_skip_summary(result.skipped)}."
            + {"dpo": " For preference data, upload CSV/XLSX or JSON/JSONL with prompt, chosen and rejected "
                      "fields (or set the field names), or correct and approve synthetic pairs.",
               "eval": " For an evaluation set, upload question/answer data or approve synthetic pairs.",
               "sft": " For instruction tuning, upload CSV/XLSX or JSON/JSONL with prompt and response columns "
                      "(or set the field names).",
               "cpt": ""}["dpo" if request.format in DPO_FORMATS else "eval" if is_eval
                          else "cpt" if request.format == "cpt_text" else "sft"]
        )
    transform_stats = {
        "documents": len(rows),
        "rows": len(result.rows),
        "synthetic_rows": synthetic_rows,
        "skipped": result.skipped,
        "detected_fields": result.detected_fields,
        "framework": "Hugging Face Datasets",
    }
    tracker.finish_stage(
        "transformation", StageStatus.COMPLETED,
        f"Made {len(result.rows)} row(s) from {len(rows)} document(s)"
        + (f" (incl. {synthetic_rows} synthetic)" if synthetic_rows else "")
        + (f"; skipped: {_skip_summary(result.skipped)}" if result.skipped else ""),
        transform_stats,
    )

    # --- Validation (typed schema, splits, statistics) ------------------------
    tracker.start_stage("dataset_validation", "Splitting and validating")
    tracker.progress(0.7)
    if is_eval:  # an evaluation set is one held-out split
        splits = Splits({"train": [], "validation": [], "test": list(result.rows)}, "document")
    else:
        splits = split_rows(result.rows, request)
    dataset_id = new_id()
    folder = work / "export"
    context = {
        "dataset_id": dataset_id,
        "project_name": project.name if project else "",
        "source": request.source,
        "source_label": _source_label(request),
        "curation_job_id": job.config.get("curation_job_id"),
        "build_job_id": job.id,
        "config_hash": job.config_hash,
        "skipped": result.skipped,
        "detected_fields": result.detected_fields,
    }
    if is_eval:
        # A synthetic row's group is its source document; hold out only the pair itself, not
        # that whole document (its other rows and pairs are not evaluation items).
        doc_ids = {r.document_id for r in result.rows if not r.synthetic_pair_id}
        context["held_out"] = {
            "document_ids": sorted(doc_ids),
            "sources": _held_sources(db, doc_ids),
            "pair_ids": sorted({r.synthetic_pair_id for r in result.rows if r.synthetic_pair_id}),
        }
    output = validate_and_export(splits, request, folder, context)
    split_summary = {name: s["rows"] for name, s in output.stats.items()}
    tracker.finish_stage(
        "dataset_validation", StageStatus.COMPLETED,
        "Schema valid; " + ", ".join(f"{n} {name}" for name, n in split_summary.items() if n)
        + (f"; {len(output.warnings)} warning(s)" if output.warnings else ""),
        {"splits": split_summary, "split_level": splits.level, "warnings": len(output.warnings),
         "framework": "Hugging Face Datasets"},
    )

    # --- Export -----------------------------------------------------------------
    tracker.start_stage("export", "Writing the export")
    tracker.progress(0.9)
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", request.name).strip("-.") or "dataset"
    zip_path = work / "export.zip"
    zip_folder(folder, output.files, zip_path, slug)
    prefix = dataset_prefix(job.project_id, dataset_id)
    stored: list[str] = []
    try:
        for rel in output.files:
            key = prefix + rel.as_posix()
            storage.put_file(key, folder / rel)
            stored.append(key)
        storage.put_file(prefix + "export.zip", zip_path)
        stored.append(prefix + "export.zip")
        total_rows = sum(split_summary.values())
        db.add(DatasetExport(
            id=dataset_id, project_id=job.project_id, job_id=job.id, name=request.name,
            format=request.format, target=request.target, source=request.source,
            config=job.config["dataset"], config_hash=job.config_hash, row_count=total_rows,
            splits=output.stats,
            report={"warnings": output.warnings, "skipped": result.skipped,
                    "detected_fields": result.detected_fields, "split_level": splits.level,
                    "files": [rel.as_posix() for rel in output.files], "zip_name": f"{slug}.zip",
                    "curation_job_id": job.config.get("curation_job_id"),
                    "synthetic": request.synthetic, "synthetic_rows": synthetic_rows,
                    "held_out": context.get("held_out"),
                    "held_out_skipped": result.skipped.get("held_out", 0)},
            samples=output.samples, storage_prefix=prefix,
        ))
        db.commit()
    except Exception:
        db.rollback()
        for key in stored:  # never leave files without a dataset row
            try:
                storage.delete(key)
            except OSError:
                logger.warning("Could not remove %s after a failed export", key)
        raise

    tracker.finish_stage("export", StageStatus.COMPLETED, f"Exported {total_rows} row(s) for {request.target}",
                         {"files": len(stored), "framework": "Hugging Face Datasets"})
    tracker.complete(
        JobStatus.COMPLETED,
        f"Built dataset '{request.name}': {total_rows} row(s)"
        + (f", {len(output.warnings)} warning(s)" if output.warnings else ""),
        {"dataset_id": dataset_id, "rows": total_rows, "splits": split_summary,
         "skipped": result.skipped, "warnings": output.warnings},
    )


def delete_dataset_files(storage: StorageBackend, dataset: DatasetExport) -> None:
    for key in list(storage.iter_keys(dataset.storage_prefix)):
        storage.delete(key)
