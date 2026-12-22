from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from app.core.enums import FileStatus
from app.core.exceptions import NotFoundError
from app.models import Document, Job, Project, SourceFile
from app.schemas.job import JobOut
from app.schemas.project import ProjectOut


def get_project_or_404(db: Session, project_id: str) -> Project:
    project = db.get(Project, project_id)
    if project is None:
        raise NotFoundError(f"Project {project_id} not found.")
    return project


def projects_out(db: Session, projects: Sequence[Project]) -> list[ProjectOut]:
    ids = [p.id for p in projects]
    if not ids:
        return []
    file_stats: dict[str, Any] = {
        row.project_id: row
        for row in db.execute(
            select(
                SourceFile.project_id,
                func.count(SourceFile.id).label("files"),
                func.sum(case((SourceFile.status == FileStatus.EXTRACTED, 1), else_=0)).label("processed"),
                func.sum(case((SourceFile.status == FileStatus.FAILED, 1), else_=0)).label("failed"),
            )
            .where(SourceFile.project_id.in_(ids))
            .group_by(SourceFile.project_id)
        )
    }
    doc_counts = dict(
        db.execute(
            select(Document.project_id, func.count(Document.id))
            .where(Document.project_id.in_(ids))
            .group_by(Document.project_id)
        ).all()
    )
    out: list[ProjectOut] = []
    for project in projects:
        stats = file_stats.get(project.id)
        item = ProjectOut.model_validate(project)
        item.file_count = stats.files if stats else 0
        item.processed_file_count = int(stats.processed or 0) if stats else 0
        item.failed_file_count = int(stats.failed or 0) if stats else 0
        item.document_count = doc_counts.get(project.id, 0)
        out.append(item)
    return out


def jobs_out(db: Session, jobs: Sequence[Job]) -> list[JobOut]:
    project_ids = {j.project_id for j in jobs if j.project_id}
    names = dict(
        db.execute(select(Project.id, Project.name).where(Project.id.in_(project_ids))).all()
    ) if project_ids else {}
    result = []
    for job in jobs:
        item = JobOut.model_validate(job)
        item.project_name = names.get(job.project_id) if job.project_id else None
        result.append(item)
    return result
