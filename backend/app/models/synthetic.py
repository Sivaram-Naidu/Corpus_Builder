from __future__ import annotations

from datetime import datetime

from sqlalchemy import Float, ForeignKey, Index, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, UTCDateTime
from app.utils.ids import new_id, utcnow


class LlmSetting(Base):
    """The language-model connection used for synthetic data (Phase 4). One row
    (id "default"). The API key is kept only in the local database, in the
    git-ignored data folder; the API never returns it."""

    __tablename__ = "llm_settings"

    id: Mapped[str] = mapped_column(String(16), primary_key=True, default="default")
    mode: Mapped[str] = mapped_column(String(8), default="api")  # api | local
    api_provider: Mapped[str] = mapped_column(String(32), default="openai")
    api_base_url: Mapped[str] = mapped_column(String(500), default="")
    api_model: Mapped[str] = mapped_column(String(200), default="")
    api_key: Mapped[str | None] = mapped_column(Text)
    local_base_url: Mapped[str] = mapped_column(String(500), default="")
    local_model: Mapped[str] = mapped_column(String(200), default="")
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow, onupdate=utcnow)


class SyntheticPair(Base):
    """One generated example (question/answer, optionally with reasoning) and its
    review state. Pairs outlive re-extraction: the source document link is
    cleared, but the source file and title stay for provenance."""

    __tablename__ = "synthetic_pairs"
    __table_args__ = (Index("ix_synthetic_project_status", "project_id", "status"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    job_id: Mapped[str] = mapped_column(String(32), index=True)
    document_id: Mapped[str | None] = mapped_column(ForeignKey("documents.id", ondelete="SET NULL"), index=True)
    source_file: Mapped[str] = mapped_column(String(500), default="")
    source_title: Mapped[str] = mapped_column(String(500), default="")
    kind: Mapped[str] = mapped_column(String(8))  # qa | cot
    question: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text)
    reasoning: Mapped[str | None] = mapped_column(Text)
    # The model's text before a reviewer's first edit (Phase 5): with the edit it
    # forms a real preference pair (edited = chosen, original = rejected).
    original_answer: Mapped[str | None] = mapped_column(Text)
    original_reasoning: Mapped[str | None] = mapped_column(Text)
    rating: Mapped[float | None] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String(16), default="pending")  # pending | approved | rejected
    review_note: Mapped[str | None] = mapped_column(String(300))  # e.g. "Judge rated 4 (< 7)"
    edited: Mapped[bool] = mapped_column(default=False)
    model: Mapped[str] = mapped_column(String(200), default="")
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    reviewed_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
