"""API output for a project's curation state."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel

from app.schemas.job import JobOut


class RuleCount(BaseModel):
    id: str
    label: str
    count: int


class CurationSummary(BaseModel):
    curated: bool  # a successful curation exists
    job_id: str | None = None
    engine: str | None = None
    finished_at: datetime | None = None
    total_documents: int
    curated_documents: int
    not_curated: int  # e.g. files re-extracted after the last curation
    kept: int = 0
    duplicates: int = 0
    rejected: int = 0
    duplicates_by_method: dict[str, int] = {}
    rejected_by_rule: list[RuleCount] = []
    kept_characters: int = 0
    kept_languages: dict[str, int] = {}
    lines_removed: int = 0
    lines_removed_by_rule: dict[str, int] = {}
    skipped: list[dict[str, Any]] = []
    rules: list[dict[str, Any]] = []
    latest_job: JobOut | None = None  # most recent curation job, any status
