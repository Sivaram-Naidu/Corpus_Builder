from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict


class SourceFileOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    project_id: str
    original_filename: str
    extension: str
    format: str
    mime_type: str
    declared_mime_type: str | None
    encoding: str | None
    size_bytes: int
    sha256: str
    status: str
    error: str | None
    document_count: int
    extraction_info: dict[str, Any]
    uploaded_at: datetime
    processed_at: datetime | None


class UploadRejection(BaseModel):
    filename: str
    error: str


class UploadResponse(BaseModel):
    accepted: list[SourceFileOut]
    rejected: list[UploadRejection]
