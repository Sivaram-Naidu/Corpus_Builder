from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import get_project_or_404, jobs_out
from app.database.session import get_db
from app.models import SyntheticPair
from app.schemas.job import JobOut
from app.schemas.synthetic import (
    BulkReview, BulkReviewResult, PairStatus, PairUpdate, SyntheticKind, SyntheticPairOut, SyntheticPairPage,
    SyntheticRequest, SyntheticSummary,
)
from app.services.synthetic.review import bulk_review, filtered, get_pair, pair_out, summary, update_pair
from app.services.synthetic.runner import create_synthetic_job

router = APIRouter(tags=["synthetic"])


@router.post("/projects/{project_id}/synthetic", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
def generate(project_id: str, request: SyntheticRequest | None = None, db: Session = Depends(get_db)) -> JobOut:
    """Start a generation job (Synthetic Data Kit + optional LLM judge)."""
    project = get_project_or_404(db, project_id)
    job = create_synthetic_job(db, project, request or SyntheticRequest())
    db.refresh(job)
    return jobs_out(db, [job])[0]


@router.get("/projects/{project_id}/synthetic/summary", response_model=SyntheticSummary)
def synthetic_summary(project_id: str, db: Session = Depends(get_db)) -> SyntheticSummary:
    get_project_or_404(db, project_id)
    return summary(db, project_id)


@router.get("/projects/{project_id}/synthetic/pairs", response_model=SyntheticPairPage)
def list_pairs(
    project_id: str,
    status_: PairStatus | None = Query(None, alias="status"),
    kind: SyntheticKind | None = None,
    q: str | None = Query(None, max_length=200),
    min_rating: float | None = Query(None, ge=0, le=10),
    max_rating: float | None = Query(None, ge=0, le=10),
    document_id: str | None = None,
    offset: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=200),
    db: Session = Depends(get_db),
) -> SyntheticPairPage:
    get_project_or_404(db, project_id)
    stmt = filtered(project_id, status=status_, kind=kind, q=q, min_rating=min_rating, max_rating=max_rating,
                    document_id=document_id)
    total = db.scalar(select(func.count()).select_from(stmt.subquery())) or 0
    rows = db.scalars(stmt.order_by(SyntheticPair.created_at, SyntheticPair.id).offset(offset).limit(limit))
    return SyntheticPairPage(items=[pair_out(p) for p in rows], total=total, offset=offset, limit=limit)


@router.patch("/synthetic/pairs/{pair_id}", response_model=SyntheticPairOut)
def edit_pair(pair_id: str, change: PairUpdate, db: Session = Depends(get_db)) -> SyntheticPairOut:
    """Approve / reject / restore a pair, or edit its text."""
    return pair_out(update_pair(db, get_pair(db, pair_id), change))


@router.delete("/synthetic/pairs/{pair_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_pair(pair_id: str, db: Session = Depends(get_db)) -> Response:
    db.delete(get_pair(db, pair_id))
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/projects/{project_id}/synthetic/review", response_model=BulkReviewResult)
def review_many(project_id: str, action: BulkReview, db: Session = Depends(get_db)) -> BulkReviewResult:
    """Approve or reject many pairs at once, e.g. every pending pair rated 8 or more."""
    get_project_or_404(db, project_id)
    return BulkReviewResult(updated=bulk_review(db, project_id, action))
