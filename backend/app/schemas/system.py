from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from app.schemas.scale import ScaleSuggestion

from app.schemas.curation import CurationRequest
from app.schemas.dataset import DatasetRequest
from app.schemas.dataset_out import DatasetOptions
from app.schemas.job import JobOut
from app.schemas.pipeline import ExtractionOptions
from app.schemas.synthetic import SyntheticRequest


class DashboardStats(BaseModel):
    total_projects: int
    uploaded_files: int
    processed_files: int
    failed_files: int
    extracted_documents: int
    total_characters: int
    generated_datasets: int
    synthetic_pairs: int = 0
    # Projects large enough that DataTrove (Phase 6) would help.
    scale_suggestions: list[ScaleSuggestion] = []
    files_by_format: dict[str, int]
    recent_jobs: list[JobOut]


class SupportedFormat(BaseModel):
    extension: str
    format: str


class Capabilities(BaseModel):
    docling: bool
    docling_version: str | None = None
    docling_ocr_engines: list[str] = []
    tesseract: bool
    dpk: bool = False
    dpk_version: str | None = None
    hf_datasets: bool = False
    hf_datasets_version: str | None = None
    synthetic_data_kit: bool = False
    synthetic_data_kit_version: str | None = None


class FrameworkStatusOut(BaseModel):
    name: str
    display_name: str
    available: bool
    integrated: bool
    mode: str
    version: str | None
    stages: list[str]
    message: str | None
    install_hint: str | None
    docs_url: str | None
    phase: str | None
    details: dict[str, Any]


class SystemInfo(BaseModel):
    app_name: str
    version: str
    supported_formats: list[SupportedFormat]
    max_file_bytes: int
    max_files_per_upload: int
    capabilities: Capabilities
    extraction_defaults: ExtractionOptions
    curation_defaults: CurationRequest
    dataset_defaults: DatasetRequest
    dataset_options: DatasetOptions
    synthetic_defaults: SyntheticRequest
    synthetic_kinds: dict[str, str]
