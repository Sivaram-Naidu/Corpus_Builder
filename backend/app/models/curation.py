from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import JSON, BigInteger, Float, ForeignKey, Index, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, UTCDateTime
from app.utils.ids import utcnow


class DocumentCuration(Base):
    """Latest curation verdict for one extracted document (one row per document).

    Nothing is deleted by curation: duplicates point at the document they
    duplicate and rejected documents list the rules they failed, so provenance
    is kept. The cleaned record (cleaned content + metadata + provenance) is in
    the curation JSONL artifact at `storage_key`, addressed by byte offset.

    The row is removed with its document (ON DELETE CASCADE), so re-extracting a
    file leaves its documents "not curated" until curation runs again."""

    __tablename__ = "document_curation"
    __table_args__ = (Index("ix_document_curation_project_status", "project_id", "status"),)

    document_id: Mapped[str] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), primary_key=True
    )
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    job_id: Mapped[str] = mapped_column(String(32), index=True)
    status: Mapped[str] = mapped_column(String(16))  # kept | duplicate | rejected
    reasons: Mapped[list[str]] = mapped_column(JSON, default=list)  # failed rule ids
    duplicate_of: Mapped[str | None] = mapped_column(String(64))
    dedup_method: Mapped[str | None] = mapped_column(String(16))  # exact | fuzzy
    char_count: Mapped[int] = mapped_column(Integer)  # after cleaning
    word_count: Mapped[int] = mapped_column(Integer)
    lines_removed: Mapped[int] = mapped_column(Integer, default=0)
    language: Mapped[str | None] = mapped_column(String(16))
    language_score: Mapped[float | None] = mapped_column(Float)
    signals: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    storage_key: Mapped[str] = mapped_column(String(512))
    byte_offset: Mapped[int] = mapped_column(BigInteger)
    byte_length: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
