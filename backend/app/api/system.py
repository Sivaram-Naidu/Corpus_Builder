from __future__ import annotations

import shutil

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import jobs_out
from app.core.config import get_settings
from app.core.enums import FileStatus
from app.database.session import get_db
from app.models import DatasetExport, Document, Job, Project, SourceFile, SyntheticPair
from app.schemas.curation import CurationRequest
from app.schemas.dataset import FORMAT_LABELS, TARGET_FORMATS, TARGET_LABELS, DatasetRequest
from app.schemas.dataset_out import DatasetOptions
from app.schemas.pipeline import ExtractionOptions
from app.schemas.synthetic import KIND_LABELS, SyntheticRequest
from app.schemas.scale import ScaleSuggestion
from app.services.scale import project_scale
from app.schemas.system import (
    Capabilities,
    DashboardStats,
    FrameworkStatusOut,
    SupportedFormat,
    SystemInfo,
)
from app.integrations.docling_adapter import get_docling_adapter
from app.integrations.dpk_adapter import get_dpk_adapter
from app.integrations.hf_datasets_adapter import hf_datasets_status
from app.integrations.sdk_adapter import get_sdk_adapter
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
            hf_datasets=(hf := hf_datasets_status()).available,
            hf_datasets_version=hf.version,
            synthetic_data_kit=(sdk := get_sdk_adapter().status()).available,
            synthetic_data_kit_version=sdk.version,
        ),
        extraction_defaults=ExtractionOptions(),
        curation_defaults=CurationRequest(),
        dataset_defaults=DatasetRequest(),
        dataset_options=DatasetOptions(
            formats=FORMAT_LABELS, targets=TARGET_LABELS,
            target_formats={t: list(f) for t, f in TARGET_FORMATS.items()},
        ),
        synthetic_defaults=SyntheticRequest(),
        synthetic_kinds=KIND_LABELS,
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
        generated_datasets=count(select(func.count(DatasetExport.id))),
        synthetic_pairs=count(select(func.count(SyntheticPair.id))),
        files_by_format=dict(
            db.execute(select(SourceFile.format, func.count(SourceFile.id)).group_by(SourceFile.format)).all()
        ),
        recent_jobs=jobs_out(db, recent),
        scale_suggestions=_scale_suggestions(db),
    )


def _scale_suggestions(db: Session) -> list[ScaleSuggestion]:
    """Projects past a DataTrove threshold. Two grouped queries pick the candidates, so the
    dashboard does not run per-project queries for every project."""
    settings = get_settings()
    candidates = {pid for pid, docs, chars in db.execute(
        select(Document.project_id, func.count(Document.id), func.coalesce(func.sum(Document.char_count), 0))
        .group_by(Document.project_id))
        if docs >= settings.scale_suggest_documents or chars >= settings.scale_suggest_chars}
    for pid, started, finished in db.execute(select(Job.project_id, Job.started_at, Job.finished_at).where(
            Job.job_type == "curate", Job.started_at.is_not(None), Job.finished_at.is_not(None))):
        if (finished - started).total_seconds() >= settings.scale_suggest_curation_seconds:
            candidates.add(pid)
    out = []
    for project_id, name in db.execute(select(Project.id, Project.name).where(Project.id.in_(candidates))).all():
        scale = project_scale(db, project_id)  # confirms with the latest curation only
        if scale["suggest_datatrove"]:
            out.append(ScaleSuggestion(project_id=project_id, project_name=name, reasons=scale["reasons"]))
    return out
