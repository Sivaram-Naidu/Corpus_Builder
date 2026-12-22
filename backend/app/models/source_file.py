from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import JSON, BigInteger, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.enums import FileStatus
from app.models.base import Base, UTCDateTime
from app.utils.ids import new_id, utcnow

if TYPE_CHECKING:
    from app.models.project import Project


class SourceFile(Base):
    """An uploaded raw file. The stored bytes are immutable (read-only on disk)."""

    __tablename__ = "source_files"
    __table_args__ = (Index("ix_source_files_project_sha", "project_id", "sha256"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    project_id: Mapped[str] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    original_filename: Mapped[str] = mapped_column(String(255))
    extension: Mapped[str] = mapped_column(String(16))
    format: Mapped[str] = mapped_column(String(16))
    declared_mime_type: Mapped[str | None] = mapped_column(String(255))
    mime_type: Mapped[str] = mapped_column(String(255))
    encoding: Mapped[str | None] = mapped_column(String(64))
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    sha256: Mapped[str] = mapped_column(String(64))
    storage_key: Mapped[str] = mapped_column(String(512))
    status: Mapped[str] = mapped_column(String(32), default=FileStatus.UPLOADED)
    error: Mapped[str | None] = mapped_column(Text)
    document_count: Mapped[int] = mapped_column(Integer, default=0)
    extraction_info: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    uploaded_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    processed_at: Mapped[datetime | None] = mapped_column(UTCDateTime)

    project: Mapped[Project] = relationship(back_populates="files")
