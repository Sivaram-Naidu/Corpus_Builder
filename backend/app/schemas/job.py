from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict


class JobStage(BaseModel):
    name: str
    label: str
    status: str
    message: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    stats: dict[str, Any] = {}


class JobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    project_id: str | None
    project_name: str | None = None
    job_type: str
    status: str
    current_stage: str | None
    progress: float
    message: str | None
    error: str | None
    config: dict[str, Any]
    config_hash: str
    stages: list[JobStage]
    result: dict[str, Any]
    app_version: str
    cancel_requested: bool = False
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
