from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel

from app.schemas.dataset import DatasetRequest


class DatasetOut(BaseModel):
    id: str
    project_id: str
    job_id: str
    name: str
    format: str
    format_label: str
    target: str
    target_label: str
    source: str
    row_count: int
    splits: dict[str, Any]  # split -> {rows, documents, chars, est_tokens, ...}
    split_files: dict[str, str]  # split -> file stem the trainer expects
    warnings: list[str]
    skipped: dict[str, int]
    skipped_labels: dict[str, str]
    detected_fields: dict[str, int]
    files: list[str]
    created_at: datetime
    download_url: str
    # Evaluation sets: what they hold out of training builds. Training builds: how much was left out.
    held_out_documents: int = 0
    held_out_pairs: int = 0
    held_out_skipped: int = 0


class DatasetDetail(DatasetOut):
    config: DatasetRequest
    config_hash: str
    samples: dict[str, list[dict[str, Any]]]
    readme: str | None


class DatasetOptions(BaseModel):
    """Choices for the UI: labels and which formats each training target reads."""

    formats: dict[str, str]
    targets: dict[str, str]
    target_formats: dict[str, list[str]]
