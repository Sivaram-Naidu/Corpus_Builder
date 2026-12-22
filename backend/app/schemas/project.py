from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.core.enums import TrainingObjective


class ProjectCreate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    name: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=5000)
    target_model: str = Field(default="", max_length=200)
    training_objective: TrainingObjective


class ProjectOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    description: str
    target_model: str
    training_objective: str
    created_at: datetime
    updated_at: datetime
    file_count: int = 0
    processed_file_count: int = 0
    failed_file_count: int = 0
    document_count: int = 0
