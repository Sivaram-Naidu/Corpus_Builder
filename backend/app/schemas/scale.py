"""Project size and the DataTrove (Phase 6) suggestion."""

from __future__ import annotations

from pydantic import BaseModel


class ScaleAdvice(BaseModel):
    documents: int
    characters: int
    last_curation_seconds: float | None
    suggest_datatrove: bool
    approaching: bool
    reasons: list[str]
    thresholds: dict[str, int]
    advice: str | None


class ScaleSuggestion(BaseModel):
    project_id: str
    project_name: str
    reasons: list[str]
