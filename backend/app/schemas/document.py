from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel


class ExtractedDocument(BaseModel):
    """The common internal schema every extractor's output is normalised to.
    One of these is written per line to the per-file extraction JSONL."""

    document_id: str
    source_file: str
    content: str
    format: str
    metadata: dict[str, Any]
    provenance: dict[str, Any]


class CurationInfo(BaseModel):
    """Latest curation verdict for a document (None = not curated yet)."""

    job_id: str
    status: str  # kept | duplicate | rejected
    reasons: list[str]
    reason_labels: list[str]
    duplicate_of: str | None
    dedup_method: str | None
    char_count: int
    word_count: int
    lines_removed: int
    language: str | None
    language_score: float | None


class DocumentSummary(BaseModel):
    id: str
    project_id: str
    source_file_id: str
    source_file: str
    job_id: str | None
    sequence: int
    format: str
    title: str | None
    char_count: int
    word_count: int
    language: str | None
    language_confidence: float | None
    page_start: int | None
    page_end: int | None
    preview: str
    metadata: dict[str, Any]
    created_at: datetime
    curation: CurationInfo | None = None


class DocumentDetail(DocumentSummary):
    content: str
    full_metadata: dict[str, Any]
    provenance: dict[str, Any]
    cleaned_content: str | None = None
    curation_details: dict[str, Any] | None = None
