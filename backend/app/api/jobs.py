from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import jobs_out
from app.core.enums import ACTIVE_JOB_STATUSES
from app.core.exceptions import ConflictError, NotFoundError
from app.database.session import get_db
from app.models import Job
from app.schemas.job import JobOut

router = APIRouter(prefix="/jobs", tags=["jobs"])


@router.get("", response_model=list[JobOut])
def list_jobs(limit: int = Query(20, ge=1, le=200), db: Session = Depends(get_db)) -> list[JobOut]:
    jobs = list(db.scalars(select(Job).order_by(Job.created_at.desc()).limit(limit)))
    return jobs_out(db, jobs)


@router.get("/{job_id}", response_model=JobOut)
def get_job(job_id: str, db: Session = Depends(get_db)) -> JobOut:
    job = db.get(Job, job_id)
    if job is None:
        raise NotFoundError(f"Job {job_id} not found.")
    return jobs_out(db, [job])[0]


@router.post("/{job_id}/cancel", response_model=JobOut)
def cancel_job(job_id: str, db: Session = Depends(get_db)) -> JobOut:
    """Ask a queued or running job to stop. It stops at its next checkpoint (normally the next
    file or document); work finished before then is kept where that makes sense."""
    job = db.get(Job, job_id)
    if job is None:
        raise NotFoundError(f"Job {job_id} not found.")
    if job.status not in ACTIVE_JOB_STATUSES:
        raise ConflictError(f"This job has already finished ({job.status}).")
    job.cancel_requested = True
    job.message = "Cancelling at the next checkpoint..."
    db.commit()
    return jobs_out(db, [job])[0]
