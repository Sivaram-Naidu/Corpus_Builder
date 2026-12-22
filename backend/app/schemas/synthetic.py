"""Synthetic data generation and review (Phase 4)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SyntheticKind = Literal["qa", "cot"]
PairStatus = Literal["pending", "approved", "rejected"]
KIND_LABELS = {"qa": "Question & answer", "cot": "Step-by-step reasoning (chain of thought)"}


class SyntheticRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: SyntheticKind = "qa"
    source: Literal["curated", "extracted"] = Field(
        "curated", description="Documents kept by curation (cleaned), or every extracted document")
    connection: Literal["default", "api", "local"] = Field(
        "default", description="Which model to use: the one selected in Settings, or force API / local")
    pairs_per_document: int = Field(5, ge=1, le=50)
    max_documents: int = Field(20, ge=1, le=5000, description="Longest-first cap, to bound time and cost")
    min_document_chars: int = Field(200, ge=0, le=100_000, description="Skip documents shorter than this")
    chunk_chars: int = Field(4000, ge=500, le=32_000, description="Text sent to the model per request")
    temperature: float = Field(0.7, ge=0.0, le=1.5)
    judge: bool = Field(True, description="Rate every pair 1-10 with the same model (the kit's curate step)")
    threshold: float = Field(7.0, ge=1.0, le=10.0, description="Pairs rated below this start as rejected")
    skip_documents_with_pairs: bool = Field(
        True, description="Don't generate again for documents that already have pairs")


class SyntheticPairOut(BaseModel):
    id: str
    project_id: str
    job_id: str
    document_id: str | None
    source_file: str
    source_title: str
    kind: SyntheticKind
    question: str
    answer: str
    reasoning: str | None
    original_answer: str | None = None
    original_reasoning: str | None = None
    rating: float | None
    status: PairStatus
    review_note: str | None
    edited: bool
    model: str
    created_at: datetime
    reviewed_at: datetime | None


class SyntheticPairPage(BaseModel):
    items: list[SyntheticPairOut]
    total: int
    offset: int
    limit: int


class SyntheticSummary(BaseModel):
    total: int
    by_status: dict[str, int]
    by_kind: dict[str, int]
    average_rating: float | None
    unrated: int
    documents: int
    corrected_approved: int = 0  # approved pairs a reviewer corrected: usable for preference data
    last_job_id: str | None = None
    last_generated_at: datetime | None = None


class PairUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: PairStatus | None = None
    question: str | None = Field(None, min_length=1, max_length=20_000)
    answer: str | None = Field(None, min_length=1, max_length=50_000)
    reasoning: str | None = Field(None, max_length=50_000)

    @field_validator("question", "answer")
    @classmethod
    def _not_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("must not be empty")
        return None if value is None else value.strip()


class BulkReview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["approve", "reject", "reset"]
    status: PairStatus | None = Field("pending", description="Only pairs currently in this state (null = any)")
    min_rating: float | None = Field(None, ge=0, le=10)
    max_rating: float | None = Field(None, ge=0, le=10)
    ids: list[str] | None = Field(None, max_length=5000)

    @model_validator(mode="after")
    def _range(self) -> BulkReview:
        if self.min_rating is not None and self.max_rating is not None and self.min_rating > self.max_rating:
            raise ValueError("min_rating must not exceed max_rating")
        return self


class BulkReviewResult(BaseModel):
    updated: int
