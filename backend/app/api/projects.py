from __future__ import annotations

import logging

from typing import Literal

from starlette.concurrency import run_in_threadpool
from fastapi import APIRouter, Depends, File, Query, Response, UploadFile, status
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.api.deps import get_project_or_404, jobs_out, projects_out
from app.api.documents import document_summary
from app.core.config import get_settings
from app.core.exceptions import FileRejected, ValidationFailed
from app.database.session import get_db
from app.models import Document, DocumentCuration, Job, Project, SourceFile
from app.schemas.common import Page
from app.schemas.document import DocumentSummary
from app.schemas.file import SourceFileOut, UploadRejection, UploadResponse
from app.schemas.job import JobOut
from app.schemas.pipeline import ProcessRequest
from app.schemas.project import ProjectCreate, ProjectOut
from app.schemas.scale import ScaleAdvice
from app.services.ingestion.upload import ingest_upload
from app.services.pipeline.runner import create_process_job
from app.services.quality import project_quality
from app.services.report import build_report, render_markdown, report_json
from app.services.scale import project_scale
from app.services.storage import get_storage

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/projects", tags=["projects"])


@router.post("", response_model=ProjectOut, status_code=status.HTTP_201_CREATED)
def create_project(payload: ProjectCreate, db: Session = Depends(get_db)) -> ProjectOut:
    project = Project(**payload.model_dump(mode="json"))
    db.add(project)
    db.commit()
    return projects_out(db, [project])[0]


@router.get("", response_model=list[ProjectOut])
def list_projects(db: Session = Depends(get_db)) -> list[ProjectOut]:
    projects = list(db.scalars(select(Project).order_by(Project.created_at.desc())))
    return projects_out(db, projects)


@router.get("/{project_id}", response_model=ProjectOut)
def get_project(project_id: str, db: Session = Depends(get_db)) -> ProjectOut:
    return projects_out(db, [get_project_or_404(db, project_id)])[0]


@router.get("/{project_id}/scale", response_model=ScaleAdvice)
def get_project_scale(project_id: str, db: Session = Depends(get_db)) -> ScaleAdvice:
    """Corpus size, and whether DataTrove (Phase 6) is now worth adding."""
    get_project_or_404(db, project_id)
    return ScaleAdvice(**project_scale(db, project_id))


@router.get("/{project_id}/quality")
def get_project_quality(project_id: str, db: Session = Depends(get_db)) -> dict:
    """Quality overview: funnel, length/language/signal distributions, findings."""
    get_project_or_404(db, project_id)
    return project_quality(db, project_id)


@router.get("/{project_id}/report")
def download_report(project_id: str, format: Literal["md", "json"] = Query("md"),
                    db: Session = Depends(get_db)) -> Response:
    """Processing report: sources, jobs with settings and config hashes, results, datasets."""
    project = get_project_or_404(db, project_id)
    report = build_report(db, project)
    safe = "".join(c if c.isalnum() or c in "-_" else "-" for c in project.name.lower()).strip("-") or "project"
    body, media = (render_markdown(report), "text/markdown") if format == "md" else (report_json(report), "application/json")
    return Response(body, media_type=f"{media}; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{safe}-processing-report.{format}"'})


@router.post("/{project_id}/upload", response_model=UploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_files(
    project_id: str,
    files: list[UploadFile] = File(..., description="One or more documents"),
    db: Session = Depends(get_db),
) -> UploadResponse:
    project = await run_in_threadpool(get_project_or_404, db, project_id)
    settings = get_settings()
    if len(files) > settings.max_files_per_upload:
        raise ValidationFailed(
            f"Too many files in one upload ({len(files)}); the limit is {settings.max_files_per_upload}."
        )
    storage = get_storage()
    accepted: list[SourceFileOut] = []
    rejected: list[UploadRejection] = []
    for upload in files:
        name = upload.filename or "(unnamed)"
        try:
            source = await ingest_upload(db, project, upload, storage=storage, settings=settings)  # commits
            accepted.append(SourceFileOut.model_validate(source))
        except FileRejected as exc:
            db.rollback()
            rejected.append(UploadRejection(filename=name, error=exc.message))
        except Exception:
            db.rollback()
            logger.exception("Failed to store upload %s", name)
            rejected.append(UploadRejection(filename=name, error="Internal error while storing the file."))
        finally:
            await upload.close()
    return UploadResponse(accepted=accepted, rejected=rejected)


@router.get("/{project_id}/files", response_model=list[SourceFileOut])
def list_files(project_id: str, db: Session = Depends(get_db)) -> list[SourceFile]:
    get_project_or_404(db, project_id)
    return list(
        db.scalars(
            select(SourceFile)
            .where(SourceFile.project_id == project_id)
            .order_by(SourceFile.uploaded_at.desc())
        )
    )


@router.post("/{project_id}/process", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
def process_project(
    project_id: str, request: ProcessRequest | None = None, db: Session = Depends(get_db)
) -> JobOut:
    project = get_project_or_404(db, project_id)
    job = create_process_job(db, project, request or ProcessRequest())
    db.refresh(job)
    return jobs_out(db, [job])[0]


@router.get("/{project_id}/jobs", response_model=list[JobOut])
def list_project_jobs(
    project_id: str, limit: int = Query(20, ge=1, le=200), db: Session = Depends(get_db)
) -> list[JobOut]:
    get_project_or_404(db, project_id)
    jobs = list(
        db.scalars(
            select(Job).where(Job.project_id == project_id).order_by(Job.created_at.desc()).limit(limit)
        )
    )
    return jobs_out(db, jobs)


@router.get("/{project_id}/documents", response_model=Page[DocumentSummary])
def list_documents(
    project_id: str,
    offset: int = Query(0, ge=0),
    limit: int = Query(25, ge=1, le=200),
    source_file_id: str | None = None,
    language: str | None = None,
    q: str | None = Query(None, max_length=200, description="Search title and preview"),
    curation: Literal["kept", "duplicate", "rejected", "uncurated"] | None = Query(
        None, description="Filter by the latest curation verdict"
    ),
    db: Session = Depends(get_db),
) -> Page[DocumentSummary]:
    from app.api.curation import curation_info, rule_labels_for_jobs

    get_project_or_404(db, project_id)
    filters = [Document.project_id == project_id]
    if curation == "uncurated":
        filters.append(DocumentCuration.document_id.is_(None))
    elif curation:
        filters.append(DocumentCuration.status == curation)
    if source_file_id:
        filters.append(Document.source_file_id == source_file_id)
    if language:
        filters.append(Document.language == language)
    if q:
        pattern = f"%{q}%"
        filters.append(or_(Document.title.ilike(pattern), Document.preview.ilike(pattern)))

    total = db.scalar(
        select(func.count(Document.id))
        .outerjoin(DocumentCuration, DocumentCuration.document_id == Document.id)
        .where(*filters)
    ) or 0
    rows = db.execute(
        select(Document, SourceFile.original_filename, DocumentCuration)
        .join(SourceFile, SourceFile.id == Document.source_file_id)
        .outerjoin(DocumentCuration, DocumentCuration.document_id == Document.id)
        .where(*filters)
        .order_by(SourceFile.uploaded_at, Document.source_file_id, Document.sequence)
        .offset(offset)
        .limit(limit)
    ).all()
    labels = rule_labels_for_jobs(db, [c.job_id for _, _, c in rows if c is not None])
    return Page[DocumentSummary](
        items=[document_summary(doc, filename, curation_info(c, labels)) for doc, filename, c in rows],
        total=total,
        offset=offset,
        limit=limit,
    )
