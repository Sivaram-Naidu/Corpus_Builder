"""When a project outgrows the laptop-scale engines, suggest DataTrove (Phase 6).

Phase 6 was skipped on purpose (Dec 2026): IBM Data Prep Kit's pure-Python
runtime handles corpora of a few GB of text comfortably. DataTrove (Hugging
Face's streaming, sharded pipeline engine) only pays off well beyond that. So
instead of installing it up front, CorpusForge watches each project's size and
curation time and recommends Phase 6 once a threshold is crossed.

Thresholds are settings (CORPUSFORGE_SCALE_*), so they can be tuned per machine.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.models import Document, Job

GB = 1_000_000_000


def _fmt_chars(n: int) -> str:
    return f"{n / GB:.1f} GB" if n >= GB / 10 else f"{n / 1_000_000:.0f} MB"


def project_scale(db: Session, project_id: str, current_curation_seconds: float | None = None) -> dict[str, Any]:
    """Size metrics and, past a threshold, a DataTrove suggestion for one project.
    `current_curation_seconds` is the duration of a curation finishing right now (not yet stored)."""
    settings = get_settings()
    docs, chars = db.execute(
        select(func.count(Document.id), func.coalesce(func.sum(Document.char_count), 0))
        .where(Document.project_id == project_id)
    ).one()
    docs, chars = int(docs), int(chars)
    last = db.scalars(
        select(Job).where(Job.project_id == project_id, Job.job_type == "curate",
                          Job.status.in_(("completed", "completed_with_errors")),
                          Job.started_at.is_not(None), Job.finished_at.is_not(None))
        .order_by(Job.finished_at.desc()).limit(1)
    ).first()
    curation_seconds = (last.finished_at - last.started_at).total_seconds() if last else None
    if current_curation_seconds is not None:
        curation_seconds = current_curation_seconds

    reasons: list[str] = []
    if chars >= settings.scale_suggest_chars:
        reasons.append(f"{_fmt_chars(chars)} of extracted text (suggestion starts at {_fmt_chars(settings.scale_suggest_chars)})")
    if docs >= settings.scale_suggest_documents:
        reasons.append(f"{docs:,} documents (suggestion starts at {settings.scale_suggest_documents:,})")
    if curation_seconds is not None and curation_seconds >= settings.scale_suggest_curation_seconds:
        reasons.append(f"the last curation took {curation_seconds / 60:.0f} minutes "
                       f"(suggestion starts at {settings.scale_suggest_curation_seconds / 60:.0f})")
    # Early notice at half a size threshold, so there is time to plan.
    approaching = not reasons and (chars >= settings.scale_suggest_chars / 2
                                   or docs >= settings.scale_suggest_documents / 2)
    return {
        "documents": docs,
        "characters": chars,
        "last_curation_seconds": curation_seconds,
        "suggest_datatrove": bool(reasons),
        "approaching": approaching,
        "reasons": reasons,
        "thresholds": {
            "characters": settings.scale_suggest_chars,
            "documents": settings.scale_suggest_documents,
            "curation_seconds": settings.scale_suggest_curation_seconds,
        },
        "advice": (
            "This project is large for the laptop-scale engines. Consider Phase 6: DataTrove (Hugging Face's "
            "streaming pipeline engine) processes the corpus in shards and can run on several machines. Ask for "
            "Phase 6 to have it added as an optional curation engine."
            if reasons else
            "This project is about halfway to the size where DataTrove (Phase 6) starts to pay off."
            if approaching else None
        ),
    }
