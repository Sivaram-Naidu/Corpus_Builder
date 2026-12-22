"""Corpus quality overview for one project (Phase 8): where documents went,
what they look like, and plain-language findings about what to fix.

Everything is computed from stored results (extraction, curation verdicts and
DPK signals, synthetic pairs, datasets); nothing is re-run. Findings use fixed,
documented thresholds so the same data always gives the same advice.
"""

from __future__ import annotations

import statistics
from collections import Counter
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import DatasetExport, Document, DocumentCuration, Job, SourceFile, SyntheticPair
from app.schemas.dataset import EVAL_FORMATS, FORMAT_LABELS
from app.services.scale import project_scale

# Character-length buckets for the histogram (upper bounds; the last is open).
LENGTH_BUCKETS = [(0, 200), (200, 500), (500, 1_000), (1_000, 2_000), (2_000, 5_000), (5_000, 10_000),
                  (10_000, 50_000), (50_000, None)]
SIGNAL_SAMPLE = 20_000  # rows read for signal distributions; enough for stable quantiles

# Thresholds behind the findings.
REJECTED_SHARE_WARN = 0.5
ONE_RULE_SHARE_WARN = 0.3
DUPLICATE_SHARE_NOTE = 0.3
LOW_LANG_SCORE = 0.5
LOW_LANG_SHARE_WARN = 0.2
SHORT_DOC_CHARS = 200
SHORT_DOC_SHARE_NOTE = 0.3
SMALL_CORPUS_DOCS = 50
MAIN_LANGUAGE_SHARE = 0.8


def _bucket_label(lo: int, hi: int | None) -> str:
    def k(n: int) -> str:
        return f"{n // 1000}k" if n >= 1000 else str(n)
    return f"{k(lo)}+" if hi is None else f"{k(lo)}–{k(hi)}"


def _histogram(values: list[int]) -> list[dict[str, Any]]:
    out = []
    for lo, hi in LENGTH_BUCKETS:
        n = sum(1 for v in values if v >= lo and (hi is None or v < hi))
        out.append({"label": _bucket_label(lo, hi), "count": n})
    return out


def _quantiles(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    values = sorted(values)
    pick = lambda q: values[min(len(values) - 1, int(q * len(values)))]  # noqa: E731
    return {"n": len(values), "p10": round(pick(0.1), 4), "median": round(statistics.median(values), 4),
            "p90": round(pick(0.9), 4)}


def project_quality(db: Session, project_id: str) -> dict[str, Any]:
    from app.api.curation import curation_summary  # the same summary the curation card shows

    files = list(db.scalars(select(SourceFile).where(SourceFile.project_id == project_id)))
    doc_count, doc_chars = db.execute(
        select(func.count(Document.id), func.coalesce(func.sum(Document.char_count), 0))
        .where(Document.project_id == project_id)).one()
    summary = curation_summary(project_id, db)
    rows = db.execute(
        select(DocumentCuration.status, DocumentCuration.char_count, DocumentCuration.language,
               DocumentCuration.language_score)
        .where(DocumentCuration.project_id == project_id)).all()
    kept = [r for r in rows if r.status == "kept"]
    kept_lengths = [r.char_count for r in kept]

    # Language mix of kept documents, with mean detection confidence.
    langs: dict[str, list[float]] = {}
    for r in kept:
        langs.setdefault(r.language or "unknown", []).append(r.language_score or 0.0)
    languages = sorted(
        ({"language": k, "count": len(v), "mean_score": round(sum(v) / len(v), 3)} for k, v in langs.items()),
        key=lambda x: -x["count"])

    # Numeric DPK / native signals: distribution for kept vs rejected documents.
    signal_rows = db.execute(
        select(DocumentCuration.status, DocumentCuration.signals)
        .where(DocumentCuration.project_id == project_id, DocumentCuration.status != "duplicate")
        .limit(SIGNAL_SAMPLE)).all()
    by_signal: dict[str, dict[str, list[float]]] = {}
    for status, signals in signal_rows:
        for key, value in (signals or {}).items():
            if isinstance(value, (int, float)) and not isinstance(value, bool) and key not in ("lang_score",):
                by_signal.setdefault(key, {}).setdefault(status, []).append(float(value))
    signals = [
        {"signal": key, "kept": _quantiles(v.get("kept", [])), "rejected": _quantiles(v.get("rejected", []))}
        for key, v in sorted(by_signal.items())
    ]

    # Synthetic pairs.
    pair_status = dict(db.execute(select(SyntheticPair.status, func.count()).where(
        SyntheticPair.project_id == project_id).group_by(SyntheticPair.status)).all())
    ratings = [r for (r,) in db.execute(select(SyntheticPair.rating).where(
        SyntheticPair.project_id == project_id, SyntheticPair.rating.is_not(None))).all()]
    rating_hist = [{"label": str(score), "count": sum(1 for r in ratings if round(r) == score)}
                   for score in range(1, 11)]

    datasets = list(db.scalars(select(DatasetExport).where(DatasetExport.project_id == project_id)
                               .order_by(DatasetExport.created_at)))
    last_curation = db.scalars(select(Job).where(
        Job.project_id == project_id, Job.job_type == "curate", Job.status == "completed")
        .order_by(Job.finished_at.desc()).limit(1)).first()

    funnel = [
        {"stage": "Files uploaded", "count": len(files)},
        {"stage": "Files extracted", "count": sum(1 for f in files if f.status == "extracted")},
        {"stage": "Documents extracted", "count": int(doc_count)},
        {"stage": "Documents kept by curation", "count": summary.kept},
    ]
    training = [d for d in datasets if d.format not in EVAL_FORMATS]
    if training:
        funnel.append({"stage": f"Rows in latest dataset ({training[-1].name})", "count": training[-1].row_count})

    scale = project_scale(db, project_id)
    findings = _findings(files, summary, kept, languages, pair_status, ratings, datasets, last_curation, scale)
    return {
        "funnel": funnel,
        "curated": summary.curated,
        "totals": {"files": len(files), "documents": int(doc_count), "characters": int(doc_chars),
                   "kept": summary.kept, "duplicates": summary.duplicates, "rejected": summary.rejected,
                   "not_curated": summary.not_curated, "kept_characters": summary.kept_characters,
                   "lines_removed": summary.lines_removed},
        "lengths": {"histogram": _histogram(kept_lengths),
                    "median": int(statistics.median(kept_lengths)) if kept_lengths else 0,
                    "p95": sorted(kept_lengths)[int(0.95 * (len(kept_lengths) - 1))] if kept_lengths else 0},
        "languages": languages,
        "rejected_by_rule": [r.model_dump() for r in summary.rejected_by_rule],
        "duplicates_by_method": summary.duplicates_by_method,
        "signals": signals,
        "synthetic": {"by_status": pair_status, "rated": len(ratings),
                      "mean_rating": round(sum(ratings) / len(ratings), 2) if ratings else None,
                      "rating_histogram": rating_hist},
        "datasets": [{"id": d.id, "name": d.name, "format": d.format, "format_label": FORMAT_LABELS.get(d.format, d.format),
                      "target": d.target, "rows": d.row_count, "created_at": d.created_at.isoformat(),
                      "est_tokens": sum(int(s.get("est_tokens", 0)) for s in (d.splits or {}).values()),
                      "warnings": len((d.report or {}).get("warnings", []))} for d in datasets],
        "findings": findings,
    }


def _finding(severity: str, title: str, detail: str) -> dict[str, str]:
    return {"severity": severity, "title": title, "detail": detail}


def _findings(files: list[SourceFile], summary: Any, kept: list[Any], languages: list[dict[str, Any]],
              pair_status: dict[str, int], ratings: list[float], datasets: list[DatasetExport],
              last_curation: Job | None, scale: dict[str, Any]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    failed = [f for f in files if f.status == "failed"]
    if failed:
        names = ", ".join(f.original_filename for f in failed[:3]) + ("…" if len(failed) > 3 else "")
        out.append(_finding("warning", f"{len(failed)} file(s) failed extraction",
                            f"{names}. Open Source files to see why; scanned PDFs may need OCR (Options)."))
    if not files:
        return [_finding("info", "No files yet", "Upload documents to start.")]
    if not summary.curated:
        out.append(_finding("info", "Not curated yet",
                            "Run Clean, deduplicate & filter to remove duplicates and low-quality documents."))
    elif summary.not_curated:
        out.append(_finding("warning", f"{summary.not_curated} document(s) not curated",
                            "They were extracted after the last curation. Re-run curation before building datasets."))
    curated = summary.kept + summary.duplicates + summary.rejected
    if curated:
        if summary.rejected / curated >= REJECTED_SHARE_WARN:
            out.append(_finding("warning", f"{summary.rejected / curated:.0%} of documents rejected",
                                "Check the filter thresholds against a few rejected documents before discarding them."))
        for rule in summary.rejected_by_rule:
            if rule.count / curated >= ONE_RULE_SHARE_WARN:
                out.append(_finding("warning", f"'{rule.label}' rejected {rule.count / curated:.0%} of documents",
                                    "One rule removing this much usually means its threshold does not fit this data."))
        if summary.duplicates / curated >= DUPLICATE_SHARE_NOTE:
            out.append(_finding("info", f"{summary.duplicates / curated:.0%} of documents are duplicates",
                                "Expected for scraped or versioned sources; they are left out of datasets."))
    if kept:
        low = sum(1 for r in kept if r.language_score is not None and r.language_score < LOW_LANG_SCORE)
        if low / len(kept) >= LOW_LANG_SHARE_WARN:
            out.append(_finding("warning", f"Uncertain language on {low / len(kept):.0%} of kept documents",
                                "Low language-detection confidence often means mixed, garbled or very short text."))
        if languages and languages[0]["count"] / len(kept) < MAIN_LANGUAGE_SHARE and len(languages) > 1:
            mix = ", ".join(f"{x['language']} {x['count']}" for x in languages[:4])
            out.append(_finding("info", "Several languages", f"Kept documents: {mix}. Filter by language if the model "
                                "should learn only one."))
        short = sum(1 for r in kept if r.char_count < SHORT_DOC_CHARS)
        if short / len(kept) >= SHORT_DOC_SHARE_NOTE:
            out.append(_finding("info", f"{short / len(kept):.0%} of kept documents are under {SHORT_DOC_CHARS} characters",
                                "Fine for Q&A rows; for continued pre-training, short fragments add little."))
        if len(kept) < SMALL_CORPUS_DOCS:
            out.append(_finding("info", f"Small corpus ({len(kept)} kept documents)",
                                "Enough to test the pipeline; fine-tuning usually needs hundreds to thousands of examples."))
    if pair_status.get("pending"):
        out.append(_finding("info", f"{pair_status['pending']} synthetic pair(s) awaiting review",
                            "Only approved pairs reach datasets."))
    if ratings and sum(ratings) / len(ratings) < 5:
        out.append(_finding("info", "Low average judge score",
                            f"{sum(ratings) / len(ratings):.1f}/10. Small local judges are harsh; spot-check before rejecting."))
    evals = [d for d in datasets if d.format in EVAL_FORMATS]
    training = [d for d in datasets if d.format not in EVAL_FORMATS]
    if training and not evals:
        out.append(_finding("info", "No evaluation set",
                            "Build an Evaluation set first, so you can measure the trained model on held-out items."))
    if evals:
        first_eval = min(d.created_at for d in evals)
        stale = [d.name for d in training if d.created_at < first_eval]
        if stale:
            out.append(_finding("warning", "Datasets built before the evaluation set",
                                f"{', '.join(stale[:3])} may contain evaluation items. Rebuild them."))
    if last_curation and last_curation.finished_at:
        older = [d.name for d in training if d.created_at < last_curation.finished_at]
        if older:
            out.append(_finding("info", "Datasets older than the last curation",
                                f"{', '.join(older[:3])} were built from an earlier curation. Rebuild for the latest data."))
    if scale["suggest_datatrove"]:
        out.append(_finding("warning", "Large corpus: consider DataTrove (Phase 6)", "; ".join(scale["reasons"])))
    if not out:
        out.append(_finding("good", "No problems found", "Extraction, curation and datasets look consistent."))
    order = {"critical": 0, "warning": 1, "info": 2, "good": 3}
    return sorted(out, key=lambda f: order[f["severity"]])
