"""Curation job (Phase 2): cleaning -> deduplication -> quality filtering.

Runs over all extracted documents of a project, so duplicates are found across
files. Engines:

* dpk    - IBM Data Prep Kit in its isolated env: exact + fuzzy dedup, quality
           and repetition annotators, fastText language ID, SQL rule filter.
* native - built-in fallback when DPK is not installed: exact dedup (same
           normalisation as DPK) and word-count / language rules.
           Fuzzy dedup and DPK-only rules are skipped and the skip is recorded.

Cleaning is always CorpusForge's own (DPK has no cleaning transform).
Nothing is deleted: every document gets a verdict (kept / duplicate of X /
rejected by rules), and the previous curation is replaced only once the whole
run has succeeded."""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import string
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

from sqlalchemy import delete, func, insert, select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.enums import JobStatus, StageStatus
from app.core.exceptions import ValidationFailed
from app.database.session import session_scope
from app.integrations.dpk_adapter import get_dpk_adapter
from app.models import Document, DocumentCuration, Job, Project, SourceFile
from app.schemas.curation import CurationRequest
from app.schemas.document import ExtractedDocument
from app.services.cleaning import clean_text
from app.services.curation.rules import EMPTY_RULE, DocFacts, Rule, build_rules
from app.services.pipeline.runner import commit_new_job, ensure_no_active_job, serialized_job_creation
from app.services.pipeline.tracker import JobTracker, build_stages
from app.services.scale import project_scale
from app.services.storage import StorageBackend, curation_key, get_storage
from app.utils.hashing import stable_hash
from app.utils.ids import utcnow
from app.utils.text import detect_language, word_count
from app.workers.job_queue import get_job_queue

logger = logging.getLogger(__name__)

CURATION_STAGES: list[tuple[str, str]] = [
    ("cleaning", "Cleaning"),
    ("deduplication", "Deduplication"),
    ("filtering", "Quality filtering"),
]
_DEDUP_STEPS = ("exact_dedup", "fuzzy_dedup")
_INSERT_BATCH = 1000
_PUNCT = str.maketrans("", "", string.punctuation)


# --------------------------------------------------------------------------- #
# Job creation
# --------------------------------------------------------------------------- #

@serialized_job_creation
def create_curation_job(db: Session, project: Project, request: CurationRequest) -> Job:
    ensure_no_active_job(db, project.id)
    total = db.scalar(select(func.count(Document.id)).where(Document.project_id == project.id)) or 0
    if total == 0:
        raise ValidationFailed("This project has no extracted documents yet. Run processing (extraction) first.")

    dpk = get_dpk_adapter().status()
    engine = request.engine
    if engine == "auto":
        engine = "dpk" if dpk.available else "native"
    elif engine == "dpk" and not dpk.available:
        raise ValidationFailed(
            f"IBM Data Prep Kit is not available: {dpk.message} Install with: {dpk.install_hint}"
        )

    rules = build_rules(request.filtering)
    skipped: list[dict[str, str]] = []
    if engine == "native":
        if request.dedup.fuzzy:
            skipped.append({"id": "fuzzy_dedup", "label": "Fuzzy (near-duplicate) deduplication",
                            "reason": "needs IBM Data Prep Kit"})
        for rule in rules:
            if rule.native is None and not rule.cleaning:
                skipped.append({"id": rule.id, "label": rule.label, "reason": "needs IBM Data Prep Kit"})
    skipped_ids = {s["id"] for s in skipped}
    resolved = request.model_copy(update={"engine": engine})
    settings = get_settings()
    config: dict[str, Any] = {
        "pipeline_version": settings.app_version,
        "stages": [name for name, _ in CURATION_STAGES],
        "curation": resolved.model_dump(mode="json"),
        "engine": engine,
        "rules": [EMPTY_RULE.describe()] + [r.describe() for r in rules if r.id not in skipped_ids],
        "skipped": skipped,
        "document_count": total,
        "engines": {
            "cleaning": "corpusforge",
            "deduplication": f"ibm-dpk {dpk.version}" if engine == "dpk" else "native",
            "filtering": f"ibm-dpk {dpk.version}" if engine == "dpk" else "native",
        },
    }
    job = Job(
        project_id=project.id,
        job_type="curate",
        status=JobStatus.QUEUED,
        config=config,
        config_hash=stable_hash(config),
        stages=build_stages(CURATION_STAGES),
        result={},
        app_version=settings.app_version,
        message=f"Queued curation of {total} document(s) ({'IBM Data Prep Kit' if engine == 'dpk' else 'native engine'}).",
    )
    commit_new_job(db, job)
    get_job_queue().submit(run_curation_job, job.id)
    return job


def run_curation_job(job_id: str) -> None:
    storage = get_storage()
    with session_scope() as db:
        job = db.get(Job, job_id)
        if job is None:
            logger.error("Job %s not found", job_id)
            return
        work = get_settings().tmp_dir / f"curate-{job.id}"
        try:
            _execute(db, job, JobTracker(db, job), storage, work)
        except Exception as exc:
            logger.exception("Curation job %s failed", job_id)
            db.rollback()
            job = db.get(Job, job_id)
            if job is not None:
                message = getattr(exc, "message", None) or f"Unexpected error: {type(exc).__name__}: {exc}"
                JobTracker(db, job).fail(message)
        finally:
            shutil.rmtree(work, ignore_errors=True)


# --------------------------------------------------------------------------- #
# Execution
# --------------------------------------------------------------------------- #

@dataclass
class DocState:
    """Per-document facts kept in memory between stages (no content)."""

    id: str
    chars_before: int
    chars: int = 0
    words: int = 0
    lines_removed: int = 0
    removed_by_rule: dict[str, int] = field(default_factory=dict)
    removed_samples: list[str] = field(default_factory=list)
    replacement_chars: int = 0
    language: str | None = None
    language_score: float | None = None
    status: str = "kept"
    reasons: list[str] = field(default_factory=list)
    duplicate_of: str | None = None
    dedup_method: str | None = None
    signals: dict[str, Any] = field(default_factory=dict)


def _execute(db: Session, job: Job, tracker: JobTracker, storage: StorageBackend, work: Path) -> None:
    tracker.start()
    request = CurationRequest.model_validate(job.config["curation"])
    engine: str = job.config["engine"]
    skipped_ids = {s["id"] for s in job.config.get("skipped", [])}
    rules = [r for r in build_rules(request.filtering) if r.id not in skipped_ids]
    # The native engine judges language itself, on the cleaned text: the value
    # stored at extraction is missing when detection was off or ran on raw text.
    # (With DPK, fastText language ID on the cleaned text replaces it later.)
    detect_native_language = engine == "native" and any(r.id in ("language", "language_confidence") for r in rules)
    work.mkdir(parents=True, exist_ok=True)

    docs = db.execute(
        select(Document.id, Document.storage_key, Document.byte_offset, Document.byte_length,
               Document.language, Document.language_confidence)
        .join(SourceFile, SourceFile.id == Document.source_file_id)
        .where(Document.project_id == job.project_id)
        .order_by(SourceFile.uploaded_at, Document.source_file_id, Document.sequence)
    ).all()
    if not docs:
        tracker.fail("The project has no extracted documents.")
        return

    # --- Stage 1: cleaning --------------------------------------------------
    tracker.start_stage("cleaning", f"Cleaning {len(docs)} document(s)")
    cleaned_path = work / "cleaned.jsonl"  # full records with cleaned content
    handoff_path = work / "handoff.jsonl"  # {document_id, contents} for dedup/filter
    states: dict[str, DocState] = {}
    order: list[str] = []
    removed_by_rule: Counter[str] = Counter()
    cleaning_rules = [r for r in rules if r.cleaning]
    chars_before = chars_after = 0
    with cleaned_path.open("w", encoding="utf-8") as cleaned_fh, \
            handoff_path.open("w", encoding="utf-8") as handoff_fh, ExitStack() as stack:
        reader = _RecordReader(storage, stack)
        for index, row in enumerate(docs):
            if index % 200 == 0:
                tracker.progress(0.3 * index / len(docs), f"Cleaning document {index + 1} of {len(docs)}")
            record = reader.read(row.storage_key, row.byte_offset, row.byte_length)
            result = clean_text(record.content, request.cleaning)
            language, language_score = row.language, row.language_confidence
            if detect_native_language:
                language, language_score = detect_language(result.text)
            state = DocState(
                id=row.id, chars_before=result.chars_before, chars=result.chars_after,
                words=word_count(result.text), lines_removed=result.lines_removed,
                removed_by_rule=dict(result.removed_by_rule), removed_samples=result.removed_samples,
                replacement_chars=result.replacement_chars,
                language=language, language_score=language_score,
            )
            removed_by_rule.update(result.removed_by_rule)
            chars_before += result.chars_before
            chars_after += result.chars_after
            if not result.text.strip():
                state.status, state.reasons = "rejected", [EMPTY_RULE.id]
            else:
                facts = _facts(state)
                failed = [r.id for r in cleaning_rules if r.native is not None and not r.native(facts)]
                if failed:
                    state.status, state.reasons = "rejected", failed
            states[row.id] = state
            order.append(row.id)
            cleaned = record.model_copy(update={"content": result.text})
            cleaned_fh.write(cleaned.model_dump_json() + "\n")
            if state.status == "kept":
                handoff_fh.write(json.dumps({"document_id": row.id, "contents": result.text}, ensure_ascii=False) + "\n")

    rejected_in_cleaning = Counter(r for s in states.values() if s.status == "rejected" for r in s.reasons)
    to_curate = sum(1 for s in states.values() if s.status == "kept")
    tracker.finish_stage(
        "cleaning", StageStatus.COMPLETED,
        f"Cleaned {len(docs)} document(s); removed {sum(removed_by_rule.values())} line(s)"
        + (f"; {sum(rejected_in_cleaning.values())} rejected" if rejected_in_cleaning else ""),
        {
            "documents": len(docs),
            "documents_changed": sum(1 for s in states.values() if s.lines_removed or s.chars != s.chars_before),
            "lines_removed": sum(removed_by_rule.values()),
            "lines_removed_by_rule": dict(removed_by_rule.most_common()),
            "chars_before": chars_before,
            "chars_after": chars_after,
            "rejected": dict(rejected_in_cleaning),
            "framework": "CorpusForge (ftfy + rules)",
        },
    )
    tracker.progress(0.3)

    # --- Stages 2 + 3: deduplication and filtering --------------------------
    if engine == "dpk":
        _run_dpk(job, tracker, request, rules, states, handoff_path, work, to_curate)
    else:
        _run_native(tracker, request, rules, states, handoff_path, to_curate)

    # --- Persist: artifact + index rows, swapped in one transaction ----------
    tracker.progress(0.95, "Saving curated documents")
    key = curation_key(job.project_id or "", job.id)
    now = utcnow()
    rows: list[dict[str, Any]] = []
    with storage.open_write(key) as out, cleaned_path.open("r", encoding="utf-8") as cleaned_fh:
        for doc_id, line in zip(order, cleaned_fh, strict=True):
            state = states[doc_id]
            record = ExtractedDocument.model_validate_json(line)
            curation = {
                "status": state.status,
                "reasons": state.reasons,
                "duplicate_of": state.duplicate_of,
                "dedup_method": state.dedup_method,
                "lines_removed": state.lines_removed,
                "lines_removed_by_rule": state.removed_by_rule,
                "removed_samples": state.removed_samples,
                "language": state.language,
                "language_score": state.language_score,
                "signals": state.signals,
            }
            curated = record.model_copy(update={
                "metadata": {**record.metadata, "curation": curation},
                "provenance": {
                    **record.provenance,
                    "curation_job_id": job.id,
                    "curation_config_hash": job.config_hash,
                    "curation_engine": engine,
                    "curated_at": now.isoformat(),
                },
            })
            data = (curated.model_dump_json() + "\n").encode("utf-8")
            offset = out.tell()
            out.write(data)
            rows.append({
                "document_id": doc_id, "project_id": job.project_id, "job_id": job.id,
                "status": state.status, "reasons": state.reasons, "duplicate_of": state.duplicate_of,
                "dedup_method": state.dedup_method, "char_count": state.chars, "word_count": state.words,
                "lines_removed": state.lines_removed, "language": state.language,
                "language_score": state.language_score, "signals": state.signals,
                "storage_key": key, "byte_offset": offset, "byte_length": len(data), "created_at": now,
            })

    db.execute(delete(DocumentCuration).where(DocumentCuration.project_id == job.project_id))
    for start in range(0, len(rows), _INSERT_BATCH):
        db.execute(insert(DocumentCuration), rows[start : start + _INSERT_BATCH])
    db.commit()  # the new verdicts are live from here on

    counts = Counter(s.status for s in states.values())
    reasons = Counter(r for s in states.values() if s.status == "rejected" for r in s.reasons)
    dups = Counter(s.dedup_method for s in states.values() if s.status == "duplicate")
    report = {
        "engine": engine,
        "documents_in": len(order),
        "documents_cleaned": sum(1 for s in states.values() if s.lines_removed),
        "lines_removed": sum(removed_by_rule.values()),
        "duplicates_removed": counts["duplicate"],
        "duplicates_by_method": dict(dups),
        "documents_filtered_out": counts["rejected"],
        "rejected_by_rule": dict(reasons.most_common()),
        "documents_kept": counts["kept"],
        "kept_characters": sum(s.chars for s in states.values() if s.status == "kept"),
        "kept_languages": dict(Counter(s.language or "unknown" for s in states.values() if s.status == "kept").most_common()),
        "skipped": job.config.get("skipped", []),
        "output_key": key,
    }
    message = (f"Kept {counts['kept']} of {len(order)} document(s): {counts['duplicate']} duplicate(s), "
               f"{counts['rejected']} rejected")
    elapsed = (utcnow() - job.started_at).total_seconds() if job.started_at else None
    scale = project_scale(db, job.project_id, current_curation_seconds=elapsed)  # this run, not the previous one
    if scale["suggest_datatrove"]:  # Phase 6 was skipped on purpose; say when it would help
        report["scale_advice"] = scale["reasons"]
        message += ". Large corpus: consider DataTrove (Phase 6)"
    tracker.complete(JobStatus.COMPLETED, message, report)
    _remove_old_artifacts(storage, job.project_id, keep=key)


def _remove_old_artifacts(storage: StorageBackend, project_id: str, keep: str) -> None:
    """Best effort: the job has already succeeded, so a file that can't be deleted
    right now (on Windows, one a reader still has open) is left for the next run,
    which sweeps every curated artifact except its own."""
    for old in list(storage.iter_keys(f"projects/{project_id}/curated/")):
        if old == keep:
            continue
        try:
            storage.delete(old)
        except OSError as exc:
            logger.warning("Could not remove old curated artifact %s (will retry next run): %s", old, exc)


def _facts(state: DocState) -> DocFacts:
    return DocFacts(words=state.words, chars=state.chars, replacement_chars=state.replacement_chars,
                    language=state.language, language_score=state.language_score)


class _RecordReader:
    """Reads extraction records by offset, keeping only the current artifact
    open (documents arrive grouped by source file)."""

    def __init__(self, storage: StorageBackend, stack: ExitStack) -> None:
        self.storage = storage
        self.key: str | None = None
        self.fh: IO[bytes] | None = None
        self._file_stack = ExitStack()
        stack.callback(self._file_stack.close)

    def read(self, key: str, offset: int, length: int) -> ExtractedDocument:
        if key != self.key:
            self._file_stack.close()
            self.fh = self._file_stack.enter_context(self.storage.open_read(key))
            self.key = key
        assert self.fh is not None
        self.fh.seek(offset)
        return ExtractedDocument.model_validate_json(self.fh.read(length))


def _run_dpk(
    job: Job,
    tracker: JobTracker,
    request: CurationRequest,
    rules: list[Rule],
    states: dict[str, DocState],
    handoff_path: Path,
    work: Path,
    to_curate: int,
) -> None:
    dedup_enabled = request.dedup.exact or request.dedup.fuzzy
    sql_rules = [{"id": r.id, "sql": r.sql} for r in rules if r.sql]
    steps: dict[str, Any] = {
        "exact_dedup": request.dedup.exact,
        "fuzzy_dedup": {"threshold": request.dedup.fuzzy_threshold,
                        "word_shingle_size": request.dedup.word_shingle_size} if request.dedup.fuzzy else None,
        "doc_quality": {"text_lang": request.filtering.quality_language},
        "repetition": any("repetition" in r.needs for r in rules),
        "lang_id": {},
        "filter": {"rules": sql_rules},
    }
    stage = {"current": None}
    step_stats: dict[str, dict[str, Any]] = {}
    labels = {"exact_dedup": "exact duplicates", "fuzzy_dedup": "near-duplicates (MinHash)",
              "doc_quality": "quality statistics", "repetition": "repetition statistics",
              "lang_id": "language identification", "filter": "applying rules"}
    weights = {"exact_dedup": 0.05, "fuzzy_dedup": 0.25, "doc_quality": 0.1, "repetition": 0.1,
               "lang_id": 0.05, "filter": 0.1}

    def finish_dedup() -> None:
        tracker.finish_stage("deduplication", StageStatus.COMPLETED, _dedup_message(step_stats),
                             {**_dedup_stats(step_stats), "framework": "IBM Data Prep Kit"})

    def enter(name: str) -> None:
        if stage["current"] == name:
            return
        if stage["current"] == "deduplication":
            finish_dedup()
        stage["current"] = name
        tracker.start_stage(name, "IBM Data Prep Kit: starting")

    progress = {"value": 0.3}

    def on_progress(event: dict[str, Any]) -> None:
        kind = event.get("event")
        if kind == "waiting":
            tracker.progress(progress["value"], "IBM Data Prep Kit: waiting for another job to finish")
        elif kind == "loading":
            tracker.progress(progress["value"], "IBM Data Prep Kit: starting worker")
        elif kind == "step_start":
            step = event["step"]
            enter("deduplication" if step in _DEDUP_STEPS else "filtering")
            tracker.progress(progress["value"], f"IBM Data Prep Kit: {labels.get(step, step)} "
                                                f"({event.get('documents', 0)} documents)")
        elif kind == "step_done":
            step_stats[event["step"]] = event.get("stats", {})
            progress["value"] = min(0.94, progress["value"] + weights.get(event["step"], 0.05))
            tracker.progress(progress["value"])

    if not dedup_enabled:
        tracker.finish_stage("deduplication", StageStatus.SKIPPED, "Deduplication is turned off.")
    if to_curate == 0:
        if dedup_enabled:
            tracker.finish_stage("deduplication", StageStatus.SKIPPED, "No documents left after cleaning.")
        tracker.finish_stage("filtering", StageStatus.SKIPPED, "No documents left after cleaning.")
        return
    if dedup_enabled:
        enter("deduplication")

    result = get_dpk_adapter().run(handoff_path, work / "verdicts.jsonl", work / "dpk", steps, on_progress)

    if stage["current"] == "deduplication":
        finish_dedup()
    if stage["current"] != "filtering":
        tracker.start_stage("filtering")
    for doc_id, verdict in result.verdicts.items():
        state = states[doc_id]
        state.signals = verdict.get("signals", {})
        if "lang" in state.signals:
            state.language = state.signals.get("lang")
            state.language_score = state.signals.get("lang_score")
        status = verdict.get("status", "kept")
        if status == "duplicate":
            state.status, state.duplicate_of = "duplicate", verdict.get("duplicate_of")
            state.dedup_method = verdict.get("dedup_method")
        elif status == "rejected":
            state.status, state.reasons = "rejected", list(verdict.get("rejected_by") or ["combined_filter"])
    filt = step_stats.get("filter", {})
    checked = filt.get("checked", 0)
    tracker.finish_stage(
        "filtering", StageStatus.COMPLETED,
        f"Checked {checked} document(s): {filt.get('accepted', checked)} accepted, {filt.get('rejected', 0)} rejected",
        {
            "checked": checked,
            "accepted": filt.get("accepted", checked),
            "rejected": filt.get("rejected", 0),
            "rejected_by_rule": filt.get("rejected_by_rule", {}),
            "languages": step_stats.get("lang_id", {}),
            "framework": "IBM Data Prep Kit",
        },
    )


def _dedup_stats(step_stats: dict[str, dict[str, Any]]) -> dict[str, Any]:
    exact = step_stats.get("exact_dedup", {})
    fuzzy = step_stats.get("fuzzy_dedup", {})
    first = exact or fuzzy
    last = fuzzy or exact
    return {
        "documents_before": first.get("documents_in", 0),
        "exact_duplicates": exact.get("duplicates", 0),
        "near_duplicates": fuzzy.get("duplicates", 0),
        "unique_documents": last.get("documents_out", 0),
        **({"fuzzy_threshold": fuzzy["threshold"]} if "threshold" in fuzzy else {}),
    }


def _dedup_message(step_stats: dict[str, dict[str, Any]]) -> str:
    s = _dedup_stats(step_stats)
    return (f"{s['exact_duplicates']} exact and {s['near_duplicates']} near-duplicate(s) found; "
            f"{s['unique_documents']} of {s['documents_before']} unique")


def normalized_hash(text: str) -> str:
    """Same normalisation as DPK's exact dedup (TransformUtils.normalize_string):
    spaces, newlines and punctuation removed, lower-cased, then SHA-256."""
    normalized = text.replace(" ", "").replace("\n", "").lower().translate(_PUNCT)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _run_native(
    tracker: JobTracker,
    request: CurationRequest,
    rules: list[Rule],
    states: dict[str, DocState],
    handoff_path: Path,
    to_curate: int,
) -> None:
    survivors: list[str] = []
    tracker.start_stage("deduplication", "Native exact deduplication")
    first_by_hash: dict[str, str] = {}
    exact = 0
    with handoff_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            doc_id = row["document_id"]
            if request.dedup.exact:
                h = normalized_hash(row["contents"])
                keeper = first_by_hash.setdefault(h, doc_id)
                if keeper != doc_id:
                    state = states[doc_id]
                    state.status, state.duplicate_of, state.dedup_method = "duplicate", keeper, "exact"
                    exact += 1
                    continue
            survivors.append(doc_id)
    if request.dedup.exact:
        tracker.finish_stage(
            "deduplication", StageStatus.COMPLETED,
            f"{exact} exact duplicate(s) found; {len(survivors)} of {to_curate} unique"
            + ("; near-duplicate detection skipped (needs IBM Data Prep Kit)" if request.dedup.fuzzy else ""),
            {"documents_before": to_curate, "exact_duplicates": exact, "near_duplicates": 0,
             "unique_documents": len(survivors), "framework": "native"},
        )
    else:
        tracker.finish_stage("deduplication", StageStatus.SKIPPED, "Exact deduplication is turned off.")
    tracker.progress(0.6)

    tracker.start_stage("filtering", "Native rule filtering")
    native_rules = [r for r in rules if r.native is not None and not r.cleaning]
    by_rule: Counter[str] = Counter()
    rejected = 0
    for doc_id in survivors:
        state = states[doc_id]
        facts = _facts(state)
        failed = [r.id for r in native_rules if not r.native(facts)]  # type: ignore[misc]
        if failed:
            state.status, state.reasons = "rejected", failed
            by_rule.update(failed)
            rejected += 1
    tracker.finish_stage(
        "filtering", StageStatus.COMPLETED,
        f"Checked {len(survivors)} document(s): {len(survivors) - rejected} accepted, {rejected} rejected",
        {"checked": len(survivors), "accepted": len(survivors) - rejected, "rejected": rejected,
         "rejected_by_rule": dict(by_rule), "framework": "native"},
    )
