"""Persists job and per-stage progress so the UI can poll it."""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from app.core.enums import JobStatus, StageStatus
from app.core.exceptions import JobCancelled
from app.models import Job
from app.utils.ids import utcnow

# Stages implemented so far, in execution order. Later phases append
# cleaning, deduplication, filtering, transformation, validation and export.
PROCESS_STAGES: list[tuple[str, str]] = [
    ("validation", "File validation"),
    ("extraction", "Document extraction"),
]


def build_stages(stages: list[tuple[str, str]] = PROCESS_STAGES) -> list[dict[str, Any]]:
    return [
        {
            "name": name,
            "label": label,
            "status": StageStatus.PENDING.value,
            "message": None,
            "started_at": None,
            "finished_at": None,
            "stats": {},
        }
        for name, label in stages
    ]


class JobTracker:
    def __init__(self, db: Session, job: Job) -> None:
        self.db = db
        self.job = job

    def _update_stage(self, name: str, **changes: Any) -> None:
        stages = [dict(stage) for stage in self.job.stages or []]
        for stage in stages:
            if stage["name"] == name:
                stage.update(changes)
        self.job.stages = stages  # reassign so SQLAlchemy sees the JSON change

    def check_cancelled(self) -> None:
        """Stop here if someone asked to cancel this job (POST /jobs/{id}/cancel).
        Called at every checkpoint, so a job stops within one step of the request."""
        self.db.refresh(self.job, attribute_names=["cancel_requested"])
        if self.job.cancel_requested:
            raise JobCancelled("Cancelled.")

    def start(self) -> None:
        self.job.status = JobStatus.RUNNING
        self.job.started_at = utcnow()
        self.job.error = None
        self.db.commit()
        self.check_cancelled()

    def start_stage(self, name: str, message: str | None = None) -> None:
        self._update_stage(
            name, status=StageStatus.RUNNING.value, started_at=utcnow().isoformat(), message=message
        )
        self.job.current_stage = name
        self.job.message = message
        self.db.commit()
        self.check_cancelled()

    def finish_stage(
        self,
        name: str,
        status: StageStatus,
        message: str | None = None,
        stats: dict[str, Any] | None = None,
    ) -> None:
        self._update_stage(
            name,
            status=status.value,
            finished_at=utcnow().isoformat(),
            message=message,
            stats=stats or {},
        )
        self.db.commit()

    def progress(self, value: float, message: str | None = None) -> None:
        self.job.progress = round(min(max(value, 0.0), 1.0), 4)
        if message is not None:
            self.job.message = message
        self.db.commit()
        self.check_cancelled()

    def complete(self, status: JobStatus, message: str, result: dict[str, Any]) -> None:
        self.job.status = status
        self.job.progress = 1.0
        self.job.message = message
        self.job.result = result
        self.job.current_stage = None
        self.job.finished_at = utcnow()
        self.db.commit()

    def fail(self, error: str) -> None:
        now = utcnow().isoformat()
        stages = []
        for stage in self.job.stages or []:
            stage = dict(stage)
            if stage["status"] == StageStatus.RUNNING.value:
                stage.update(status=StageStatus.FAILED.value, finished_at=now, message=error)
            elif stage["status"] == StageStatus.PENDING.value:
                stage.update(status=StageStatus.SKIPPED.value)
            stages.append(stage)
        self.job.stages = stages
        self.job.status = JobStatus.FAILED
        self.job.error = error
        self.job.message = error
        self.job.current_stage = None
        self.job.finished_at = utcnow()
        self.db.commit()
