from __future__ import annotations

from collections.abc import Iterable

from fastapi import APIRouter, Depends, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import get_project_or_404, jobs_out
from app.core.enums import JobStatus
from app.database.session import get_db
from app.models import Document, DocumentCuration, Job
from app.schemas.curation import CurationRequest
from app.schemas.curation_out import CurationSummary, RuleCount
from app.schemas.document import CurationInfo
from app.schemas.job import JobOut
from app.services.curation.rules import label_for
from app.services.curation.runner import create_curation_job

router = APIRouter(prefix="/projects", tags=["curation"])


@router.post("/{project_id}/curate", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
def curate_project(
    project_id: str, request: CurationRequest | None = None, db: Session = Depends(get_db)
) -> JobOut:
    """Clean, deduplicate and filter all extracted documents of the project."""
    project = get_project_or_404(db, project_id)
    job = create_curation_job(db, project, request or CurationRequest())
    db.refresh(job)
    return jobs_out(db, [job])[0]


@router.get("/{project_id}/curation", response_model=CurationSummary)
def curation_summary(project_id: str, db: Session = Depends(get_db)) -> CurationSummary:
    get_project_or_404(db, project_id)
    total = db.scalar(select(func.count(Document.id)).where(Document.project_id == project_id)) or 0
    counts = dict(db.execute(
        select(DocumentCuration.status, func.count())
        .where(DocumentCuration.project_id == project_id)
        .group_by(DocumentCuration.status)
    ).all())
    curated = sum(counts.values())
    latest = db.scalar(
        select(Job).where(Job.project_id == project_id, Job.job_type == "curate").order_by(Job.created_at.desc())
    )
    applied_job_id = db.scalar(
        select(DocumentCuration.job_id).where(DocumentCuration.project_id == project_id).limit(1)
    )
    applied = db.get(Job, applied_job_id) if applied_job_id else None
    summary = CurationSummary(
        curated=applied is not None,
        total_documents=total,
        curated_documents=curated,
        not_curated=max(total - curated, 0),
        kept=counts.get("kept", 0),
        duplicates=counts.get("duplicate", 0),
        rejected=counts.get("rejected", 0),
        latest_job=jobs_out(db, [latest])[0] if latest else None,
    )
    if applied is not None:
        labels = _labels(applied)
        result = applied.result or {}
        cleaning = next((s for s in applied.stages if s["name"] == "cleaning"), {}).get("stats", {})
        # Live counts (re-extraction may have removed some rows since the run).
        reasons = db.execute(
            select(DocumentCuration.reasons).where(
                DocumentCuration.project_id == project_id, DocumentCuration.status == "rejected"
            )
        ).scalars()
        by_rule: dict[str, int] = {}
        for rule_ids in reasons:
            for rule_id in rule_ids or []:
                by_rule[rule_id] = by_rule.get(rule_id, 0) + 1
        methods = dict(db.execute(
            select(DocumentCuration.dedup_method, func.count())
            .where(DocumentCuration.project_id == project_id, DocumentCuration.status == "duplicate")
            .group_by(DocumentCuration.dedup_method)
        ).all())
        langs = dict(db.execute(
            select(func.coalesce(DocumentCuration.language, "unknown"), func.count())
            .where(DocumentCuration.project_id == project_id, DocumentCuration.status == "kept")
            .group_by(func.coalesce(DocumentCuration.language, "unknown"))
        ).all())
        summary = summary.model_copy(update={
            "job_id": applied.id,
            "engine": applied.config.get("engine"),
            "finished_at": applied.finished_at,
            "duplicates_by_method": {k or "unknown": v for k, v in methods.items()},
            "rejected_by_rule": [
                RuleCount(id=r, label=labels.get(r, label_for(r)), count=c)
                for r, c in sorted(by_rule.items(), key=lambda kv: -kv[1])
            ],
            "kept_characters": int(db.scalar(
                select(func.coalesce(func.sum(DocumentCuration.char_count), 0))
                .where(DocumentCuration.project_id == project_id, DocumentCuration.status == "kept")
            ) or 0),
            "kept_languages": dict(sorted(langs.items(), key=lambda kv: -kv[1])),
            "lines_removed": int(cleaning.get("lines_removed", result.get("lines_removed", 0))),
            "lines_removed_by_rule": cleaning.get("lines_removed_by_rule", {}),
            "skipped": applied.config.get("skipped", []),
            "rules": applied.config.get("rules", []),
        })
    return summary


def _labels(job: Job) -> dict[str, str]:
    return {r["id"]: r["label"] for r in (job.config or {}).get("rules", [])}


def rule_labels_for_jobs(db: Session, job_ids: Iterable[str]) -> dict[str, dict[str, str]]:
    ids = {j for j in job_ids if j}
    if not ids:
        return {}
    return {job.id: _labels(job) for job in db.scalars(select(Job).where(Job.id.in_(ids)))}


def curation_info(row: DocumentCuration | None, labels: dict[str, dict[str, str]]) -> CurationInfo | None:
    if row is None:
        return None
    job_labels = labels.get(row.job_id, {})
    return CurationInfo(
        job_id=row.job_id,
        status=row.status,
        reasons=list(row.reasons or []),
        reason_labels=[job_labels.get(r, label_for(r)) for r in row.reasons or []],
        duplicate_of=row.duplicate_of,
        dedup_method=row.dedup_method,
        char_count=row.char_count,
        word_count=row.word_count,
        lines_removed=row.lines_removed,
        language=row.language,
        language_score=row.language_score,
    )


__all__ = ["JobStatus", "curation_info", "router", "rule_labels_for_jobs"]
