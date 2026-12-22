from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import JSON, ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, UTCDateTime
from app.utils.ids import new_id, utcnow


class DatasetExport(Base):
    """A built training dataset (Phase 3): one export folder in storage under
    `storage_prefix`, plus `export.zip` for download. Rows exist only for
    successful builds; the build job records configuration and progress."""

    __tablename__ = "datasets"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    job_id: Mapped[str] = mapped_column(String(32), index=True)
    name: Mapped[str] = mapped_column(String(100))
    format: Mapped[str] = mapped_column(String(32))
    target: Mapped[str] = mapped_column(String(16))
    source: Mapped[str] = mapped_column(String(16))
    config: Mapped[dict[str, Any]] = mapped_column(JSON)
    config_hash: Mapped[str] = mapped_column(String(64))
    row_count: Mapped[int] = mapped_column(Integer)
    splits: Mapped[dict[str, Any]] = mapped_column(JSON)  # split -> stats
    report: Mapped[dict[str, Any]] = mapped_column(JSON)  # warnings, skipped, detected fields, files
    samples: Mapped[dict[str, Any]] = mapped_column(JSON)  # split -> first rows
    storage_prefix: Mapped[str] = mapped_column(String(512))
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
