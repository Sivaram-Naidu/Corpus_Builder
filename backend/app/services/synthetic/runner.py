"""Synthetic data jobs (Phase 4): generation -> LLM judge, then human review.

Picks documents (kept by curation, or all extracted), hands their cleaned text
to Meta Synthetic Data Kit in its isolated environment, and stores every
generated example as a `SyntheticPair` waiting for review. With the judge on,
the same model rates each pair 1-10 and pairs below the threshold start as
rejected (with the reason), so a reviewer can still restore them. Nothing
generated reaches a dataset until a person approves it."""

from __future__ import annotations

import json
import logging
import shutil
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.enums import JobStatus, StageStatus
from app.core.exceptions import CorpusForgeError, JobCancelled, ValidationFailed
from app.integrations.sdk_adapter import get_sdk_adapter
from app.models import Document, DocumentCuration, Job, Project, SourceFile, SyntheticPair
from app.schemas.synthetic import KIND_LABELS, SyntheticRequest
from app.services.curation.runner import _RecordReader
from app.services.llm.connection import get_llm_setting, require_connection
from app.services.pipeline.runner import commit_new_job, ensure_no_active_job, serialized_job_creation
from app.services.pipeline.tracker import JobTracker, build_stages
from app.services.storage import get_storage
from app.utils.hashing import stable_hash
from app.workers.job_queue import get_job_queue

logger = logging.getLogger(__name__)

SYNTHETIC_STAGES: list[tuple[str, str]] = [
    ("synthetic_generation", "Synthetic generation"),
    ("synthetic_judging", "LLM judge"),
]


def _candidates(db: Session, project_id: str, request: SyntheticRequest) -> list[Any]:
    """(document_id, filename, title, storage_key, offset, length, chars), longest first."""
    if request.source == "curated":
        stmt = (
            select(Document.id, SourceFile.original_filename, Document.title, DocumentCuration.storage_key,
                   DocumentCuration.byte_offset, DocumentCuration.byte_length, Document.char_count)
            .join(DocumentCuration, DocumentCuration.document_id == Document.id)
            .join(SourceFile, SourceFile.id == Document.source_file_id)
            .where(Document.project_id == project_id, DocumentCuration.status == "kept")
        )
    else:
        stmt = (
            select(Document.id, SourceFile.original_filename, Document.title, Document.storage_key,
                   Document.byte_offset, Document.byte_length, Document.char_count)
            .join(SourceFile, SourceFile.id == Document.source_file_id)
            .where(Document.project_id == project_id)
        )
    stmt = stmt.where(Document.char_count >= request.min_document_chars)
    if request.skip_documents_with_pairs:
        has_pairs = select(SyntheticPair.document_id).where(
            SyntheticPair.project_id == project_id, SyntheticPair.document_id.is_not(None))
        stmt = stmt.where(Document.id.not_in(has_pairs))
    stmt = stmt.order_by(Document.char_count.desc(), Document.id).limit(request.max_documents)
    return list(db.execute(stmt).all())


@serialized_job_creation
def create_synthetic_job(db: Session, project: Project, request: SyntheticRequest) -> Job:
    ensure_no_active_job(db, project.id)
    adapter_status = get_sdk_adapter().require()
    conn = require_connection(db, None if request.connection == "default" else request.connection)
    if request.source == "curated" and not db.scalar(
        select(func.count()).select_from(DocumentCuration).where(
            DocumentCuration.project_id == project.id, DocumentCuration.status == "kept")):
        raise ValidationFailed("No curated documents to generate from. Run curation first, "
                               "or generate from extracted documents.")
    docs = _candidates(db, project.id, request)
    if not docs:
        raise ValidationFailed(
            f"No documents to generate from: none have at least {request.min_document_chars} characters"
            + (" and no pairs yet (turn off 'skip documents that already have pairs' to generate again)."
               if request.skip_documents_with_pairs else ".")
        )
    config = {
        "synthetic": request.model_dump(mode="json"),
        "connection": {"mode": conn.mode, "base_url": conn.base_url, "model": conn.model},
        "document_ids": [d[0] for d in docs],
        "engines": {"synthetic-data-kit": adapter_status.version},
    }
    job = Job(
        project_id=project.id, job_type="synthetic", status=JobStatus.QUEUED, config=config,
        config_hash=stable_hash(config), stages=build_stages(SYNTHETIC_STAGES), result={},
        app_version=get_settings().app_version,
        message=f"Queued {KIND_LABELS[request.kind].lower()} generation for {len(docs)} document(s) "
        f"with {conn.label}.",
    )
    commit_new_job(db, job)
    get_job_queue().submit(run_synthetic_job, job.id)
    return job


def run_synthetic_job(job_id: str) -> None:
    from app.database.session import session_scope

    with session_scope() as db:
        job = db.get(Job, job_id)
        if job is None:
            logger.error("Job %s not found", job_id)
            return
        work = get_settings().tmp_dir / f"synthetic-{job.id}"
        try:
            _execute(db, job, JobTracker(db, job), work)
        except Exception as exc:
            if isinstance(exc, CorpusForgeError):
                logger.warning("Synthetic job %s failed: %s", job_id, exc.message)
            else:
                logger.exception("Synthetic job %s failed", job_id)
            db.rollback()
            job = db.get(Job, job_id)
            if job is not None:
                message = getattr(exc, "message", None) or f"Unexpected error: {type(exc).__name__}: {exc}"
                JobTracker(db, job).fail(message)
        finally:
            shutil.rmtree(work, ignore_errors=True)


def _api_key_for(db: Session, connection: dict[str, Any]) -> str | None:
    """The saved key, but only for the API host the job was queued with: a key is
    never sent to a URL it wasn't saved for."""
    if connection["mode"] != "api":
        return None
    row = get_llm_setting(db)
    conn = require_connection(db, "api")
    if row.api_base_url != connection["base_url"]:
        raise ValidationFailed("The API settings changed after this job was queued. Start it again.")
    return conn.api_key


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def _execute(db: Session, job: Job, tracker: JobTracker, work: Path) -> None:
    tracker.start()
    request = SyntheticRequest.model_validate(job.config["synthetic"])
    connection = job.config["connection"]
    api_key = _api_key_for(db, connection)
    work.mkdir(parents=True, exist_ok=True)
    storage = get_storage()

    tracker.start_stage("synthetic_generation", f"Preparing documents for {connection['model']}")
    wanted = job.config["document_ids"]
    rows = {r[0]: r for r in _candidates(db, job.project_id, request.model_copy(update={
        "max_documents": 5000, "min_document_chars": 0, "skip_documents_with_pairs": False}))}
    handoff = work / "documents.jsonl"
    info: dict[str, tuple[str, str]] = {}
    with ExitStack() as stack, handoff.open("w", encoding="utf-8") as fh:
        reader = _RecordReader(storage, stack)
        for doc_id in wanted:
            row = rows.get(doc_id)
            if row is None:
                continue  # re-extracted or re-curated since the job was queued
            _, filename, title, key, offset, length, _chars = row
            text = reader.read(key, offset, length).content.strip()
            if len(text) < request.min_document_chars:
                continue
            info[doc_id] = (filename, title or filename)
            fh.write(json.dumps({"document_id": doc_id, "title": title or filename, "contents": text},
                                ensure_ascii=False) + "\n")
    if not info:
        raise ValidationFailed("None of the selected documents are available any more (they may have been "
                               "re-extracted or re-curated). Start the generation again.")

    total = len(info)
    tracker.progress(0.02, f"Connecting to {connection['model']}")

    def on_progress(event: dict[str, Any]) -> None:
        kind = event.get("event")
        if kind == "waiting":
            tracker.progress(0.02, "Waiting for another generation run to finish")
        elif kind == "connected":
            tracker.progress(0.03, f"Connected to {connection['model']} ({event.get('seconds')}s for a test reply)")
        elif kind == "document_done":
            tracker.check_cancelled()  # stop as soon as a document is finished, before the next one
        elif kind == "document_started":
            index = int(event.get("index", 0))
            tracker.progress(0.03 + 0.95 * index / total,
                             f"Document {index + 1} of {total}: {str(event.get('title', ''))[:80]}")

    try:
        result = get_sdk_adapter().run(
            handoff, work / "pairs.jsonl", work / "sdk",
            base_url=connection["base_url"], model=connection["model"], api_key=api_key,
            local=connection["mode"] == "local", kind=request.kind,
            pairs_per_document=request.pairs_per_document, chunk_chars=request.chunk_chars,
            temperature=request.temperature, judge=request.judge, on_progress=on_progress,
        )
    except JobCancelled:
        # The worker writes each document's pairs as soon as it finishes it: keep those.
        partial = work / "pairs.jsonl"
        pairs = []
        for line in (partial.read_text(encoding="utf-8").splitlines() if partial.is_file() else []):
            try:
                pairs.append(json.loads(line))
            except json.JSONDecodeError:
                break  # the line being written when the worker was stopped
        stored = _store_pairs(db, job, request, connection, info, pairs)[0]
        db.commit()
        raise JobCancelled(f"Cancelled. Kept {stored} pair(s) from the documents finished before the cancel; "
                           "they are in the review queue.") from None
    totals = result.totals
    errors = [d["error"] for d in result.documents.values() if d.get("error")]
    if not result.pairs and errors:
        raise ValidationFailed(f"The model produced no pairs. Last error: {errors[-1]}")

    stored, repeats, below, unrated = _store_pairs(db, job, request, connection, info, result.pairs)
    db.commit()

    failed_docs = sum(1 for d in result.documents.values() if not d.get("pairs") and d.get("error"))
    empty_docs = sum(1 for d in result.documents.values() if not d.get("pairs") and not d.get("error"))
    generation_stats = {
        "documents": total, "documents_with_pairs": totals.get("with_pairs", 0),
        "failed_documents": failed_docs, "empty_documents": empty_docs, "pairs": stored,
        "repeats_skipped": repeats, "model_calls": totals.get("calls"),
        "failed_calls": totals.get("failed_calls"), "seconds": totals.get("seconds"),
        "framework": "Meta Synthetic Data Kit",
    }
    gen_status = StageStatus.COMPLETED_WITH_ERRORS if failed_docs or totals.get("failed_calls") else StageStatus.COMPLETED
    tracker.finish_stage(
        "synthetic_generation", gen_status,
        f"Generated {stored} pair(s) from {totals.get('with_pairs', 0)} of {total} document(s)"
        + (f"; {failed_docs} document(s) failed" if failed_docs else "")
        + (f"; {empty_docs} produced nothing usable" if empty_docs else ""),
        generation_stats,
    )

    if request.judge:
        tracker.start_stage("synthetic_judging", "Applying judge scores")
        ratings = [p.get("rating") for p in result.pairs if p.get("rating") is not None]
        tracker.finish_stage(
            "synthetic_judging", StageStatus.COMPLETED,
            f"{stored - below - unrated} at or above {request.threshold:g}, {below} below"
            + (f", {unrated} unrated" if unrated else ""),
            {"passed": stored - below - unrated, "below_threshold": below, "unrated": unrated,
             "average_rating": round(sum(ratings) / len(ratings), 2) if ratings else None,
             "threshold": request.threshold, "framework": "Meta Synthetic Data Kit (curate prompt)"},
        )
    else:
        tracker.finish_stage("synthetic_judging", StageStatus.SKIPPED, "Judge turned off")

    message = (f"Generated {stored} pair(s) for review from {total} document(s)"
               + (f"; {below} rated below {request.threshold:g}" if below else ""))
    if stored == 0:
        message = (f"The model returned no usable pairs for {total} document(s). Try a larger model, "
                   "or fewer pairs per document.")
    tracker.complete(
        JobStatus.COMPLETED, message,
        {"pairs": stored, "below_threshold": below, "unrated": unrated, "documents": total,
         "failed_documents": failed_docs, "errors": errors[-3:], "model": connection["model"]},
    )


def _store_pairs(db: Session, job: Job, request: Any, connection: dict[str, Any],
                 info: dict[str, tuple[str, str]], pairs: list[dict[str, Any]]) -> tuple[int, int, int, int]:
    """Save generated pairs, skipping questions their document already has.
    Returns (stored, repeats, below threshold, unrated)."""
    existing = {
        (doc, _norm(q)) for doc, q in db.execute(
            select(SyntheticPair.document_id, SyntheticPair.question).where(
                SyntheticPair.project_id == job.project_id, SyntheticPair.document_id.in_(list(info))))
    }
    stored = repeats = below = unrated = 0
    for pair in pairs:
        doc_id = pair["document_id"]
        if doc_id not in info or (doc_id, _norm(pair["question"])) in existing:
            repeats += 1
            continue
        existing.add((doc_id, _norm(pair["question"])))
        rating = pair.get("rating")
        status, note = "pending", None
        if request.judge and rating is None:
            unrated += 1
            note = "The judge gave no usable score"
        elif request.judge and rating < request.threshold:
            below += 1
            status, note = "rejected", f"Judge rated {rating:g} (below {request.threshold:g})"
        filename, title = info[doc_id]
        db.add(SyntheticPair(
            project_id=job.project_id, job_id=job.id, document_id=doc_id, source_file=filename[:500],
            source_title=title[:500], kind=request.kind, question=pair["question"], answer=pair["answer"],
            reasoning=pair.get("reasoning") or None, rating=rating, status=status, review_note=note,
            model=connection["model"][:200],
        ))
        stored += 1
    return stored, repeats, below, unrated
