from __future__ import annotations

import shutil

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import jobs_out
from app.core.config import get_settings
from app.core.enums import FileStatus
from app.database.session import get_db
from app.models import Document, Job, Project, SourceFile
from app.schemas.curation import CurationRequest
from app.schemas.pipeline import ExtractionOptions
from app.schemas.system import (
    Capabilities,
    DashboardStats,
    FrameworkStatusOut,
    SupportedFormat,
    SystemInfo,
)
from app.integrations.docling_adapter import get_docling_adapter
from app.integrations.dpk_adapter import get_dpk_adapter
from app.integrations.registry import all_framework_statuses
from app.services.ingestion.file_types import EXTENSION_FORMATS

router = APIRouter(tags=["system"])


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/system/info", response_model=SystemInfo)
def system_info() -> SystemInfo:
    settings = get_settings()
    return SystemInfo(
        app_name=settings.app_name,
        version=settings.app_version,
        supported_formats=[SupportedFormat(extension=e, format=f) for e, f in EXTENSION_FORMATS.items()],
        max_file_bytes=settings.max_file_bytes,
        max_files_per_upload=settings.max_files_per_upload,
        capabilities=Capabilities(
            docling=(docling := get_docling_adapter().status()).available,
            docling_version=docling.version,
            docling_ocr_engines=docling.details.get("ocr_engines", []),
            tesseract=shutil.which("tesseract") is not None,
            dpk=(dpk := get_dpk_adapter().status()).available,
            dpk_version=dpk.version,
        ),
        extraction_defaults=ExtractionOptions(),
        curation_defaults=CurationRequest(),
    )


@router.get("/integrations", response_model=list[FrameworkStatusOut])
def integrations(refresh: bool = False) -> list[FrameworkStatusOut]:
    """Availability, version and integration status of every framework."""
    return [FrameworkStatusOut(**s.as_dict()) for s in all_framework_statuses(refresh=refresh)]


@router.get("/stats", response_model=DashboardStats)
def dashboard_stats(db: Session = Depends(get_db)) -> DashboardStats:
    def count(stmt: object) -> int:
        return int(db.scalar(stmt) or 0)  # type: ignore[call-overload]

    recent = list(db.scalars(select(Job).order_by(Job.created_at.desc()).limit(10)))
    return DashboardStats(
        total_projects=count(select(func.count(Project.id))),
        uploaded_files=count(select(func.count(SourceFile.id))),
        processed_files=count(
            select(func.count(SourceFile.id)).where(SourceFile.status == FileStatus.EXTRACTED)
        ),
        failed_files=count(
            select(func.count(SourceFile.id)).where(SourceFile.status == FileStatus.FAILED)
        ),
        extracted_documents=count(select(func.count(Document.id))),
        total_characters=count(select(func.coalesce(func.sum(Document.char_count), 0))),
        generated_datasets=0,  # dataset generation arrives in Phase 4
        files_by_format=dict(
            db.execute(select(SourceFile.format, func.count(SourceFile.id)).group_by(SourceFile.format)).all()
        ),
        recent_jobs=jobs_out(db, recent),
    )
