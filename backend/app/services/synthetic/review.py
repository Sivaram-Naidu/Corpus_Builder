"""Review queue for generated pairs: list, edit, approve/reject, bulk actions."""

from __future__ import annotations

from typing import Any

from sqlalchemy import Select, case, func, or_, select, update
from sqlalchemy.orm import Session

from app.core.exceptions import NotFoundError
from app.models import Job, SyntheticPair
from app.schemas.synthetic import BulkReview, PairUpdate, SyntheticPairOut, SyntheticSummary
from app.utils.ids import utcnow


def pair_out(p: SyntheticPair) -> SyntheticPairOut:
    return SyntheticPairOut.model_validate(p, from_attributes=True)


def get_pair(db: Session, pair_id: str) -> SyntheticPair:
    pair = db.get(SyntheticPair, pair_id)
    if pair is None:
        raise NotFoundError(f"Pair {pair_id} not found.")
    return pair


def filtered(project_id: str, *, status: str | None = None, kind: str | None = None, q: str | None = None,
             min_rating: float | None = None, max_rating: float | None = None,
             document_id: str | None = None) -> Select[Any]:
    stmt = select(SyntheticPair).where(SyntheticPair.project_id == project_id)
    if status:
        stmt = stmt.where(SyntheticPair.status == status)
    if kind:
        stmt = stmt.where(SyntheticPair.kind == kind)
    if document_id:
        stmt = stmt.where(SyntheticPair.document_id == document_id)
    if min_rating is not None:
        stmt = stmt.where(SyntheticPair.rating >= min_rating)
    if max_rating is not None:
        stmt = stmt.where(SyntheticPair.rating <= max_rating)
    if q and q.strip():
        like = f"%{q.strip().lower()}%"
        stmt = stmt.where(or_(func.lower(SyntheticPair.question).like(like), func.lower(SyntheticPair.answer).like(like),
                              func.lower(SyntheticPair.source_title).like(like)))
    return stmt


def summary(db: Session, project_id: str) -> SyntheticSummary:
    base = SyntheticPair.project_id == project_id
    by_status = dict(db.execute(select(SyntheticPair.status, func.count()).where(base).group_by(SyntheticPair.status)).all())
    by_kind = dict(db.execute(select(SyntheticPair.kind, func.count()).where(base).group_by(SyntheticPair.kind)).all())
    avg, unrated, docs = db.execute(select(
        func.avg(SyntheticPair.rating),
        func.sum(case((SyntheticPair.rating.is_(None), 1), else_=0)),
        func.count(func.distinct(SyntheticPair.document_id)),
    ).where(base)).one()
    corrected = db.scalar(select(func.count()).where(
        base, SyntheticPair.status == "approved", SyntheticPair.original_answer.is_not(None))) or 0
    last = db.execute(select(Job.id, Job.finished_at).where(
        Job.project_id == project_id, Job.job_type == "synthetic").order_by(Job.created_at.desc()).limit(1)).first()
    return SyntheticSummary(
        total=sum(by_status.values()), by_status={s: by_status.get(s, 0) for s in ("pending", "approved", "rejected")},
        by_kind=by_kind, average_rating=round(avg, 2) if avg is not None else None, unrated=unrated or 0,
        documents=docs or 0, corrected_approved=corrected, last_job_id=last[0] if last else None, last_generated_at=last[1] if last else None,
    )


def update_pair(db: Session, pair: SyntheticPair, change: PairUpdate) -> SyntheticPair:
    data = change.model_dump(exclude_unset=True)
    # Keep the model's own answer the first time a reviewer changes it.
    changes_text = (("answer" in data and data["answer"] != pair.answer)
                    or ("reasoning" in data and (data["reasoning"] or None) != pair.reasoning))
    if changes_text and pair.original_answer is None:
        pair.original_answer = pair.answer
        pair.original_reasoning = pair.reasoning
    for field in ("question", "answer", "reasoning"):
        if field in data and data[field] != getattr(pair, field):
            value = data[field]
            setattr(pair, field, value.strip() or None if field == "reasoning" and value is not None else value)
            pair.edited = True
    if "status" in data and data["status"] != pair.status:
        pair.status = data["status"]
        pair.reviewed_at = utcnow() if data["status"] != "pending" else None
        if data["status"] == "approved":
            pair.review_note = None  # a person overrode the judge
    db.commit()
    db.refresh(pair)
    return pair


def bulk_review(db: Session, project_id: str, action: BulkReview) -> int:
    stmt = update(SyntheticPair).where(SyntheticPair.project_id == project_id)
    if action.status:
        stmt = stmt.where(SyntheticPair.status == action.status)
    if action.ids is not None:
        stmt = stmt.where(SyntheticPair.id.in_(action.ids))
    if action.min_rating is not None:
        stmt = stmt.where(SyntheticPair.rating >= action.min_rating)
    if action.max_rating is not None:
        stmt = stmt.where(SyntheticPair.rating <= action.max_rating)
    new_status = {"approve": "approved", "reject": "rejected", "reset": "pending"}[action.action]
    values: dict[str, Any] = {"status": new_status, "reviewed_at": None if new_status == "pending" else utcnow()}
    result = db.execute(stmt.values(**values).execution_options(synchronize_session=False))
    db.commit()
    return result.rowcount or 0
