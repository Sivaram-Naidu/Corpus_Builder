"""Processing report (Phase 8): a reproducible record of everything done to a
project, for audits and for rebuilding the corpus.

Covers sources (with SHA-256), every job (engine, settings, config hash, app
version, timing, outcome), curation results, synthetic generation, datasets
(with config hashes and evaluation hold-outs) and the quality findings.
Available as JSON (machine-readable) or Markdown (readable on GitHub).

Secrets never appear: job configs do not hold API keys, and as a second guard
any config field whose name looks like a credential is replaced.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.integrations.registry import all_framework_statuses
from app.models import DatasetExport, Job, Project, SourceFile, SyntheticPair
from app.services.quality import project_quality

_SECRET = re.compile(r"(api[_-]?key|token|secret|password|authorization)", re.I)
REPORT_VERSION = 1


def _redact(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: ("[redacted]" if _SECRET.search(str(k)) and v else _redact(v)) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact(v) for v in value]
    return value


def _iso(dt: datetime | None) -> str | None:
    return dt.isoformat() if dt else None


def build_report(db: Session, project: Project) -> dict[str, Any]:
    files = list(db.scalars(select(SourceFile).where(SourceFile.project_id == project.id)
                            .order_by(SourceFile.uploaded_at)))
    jobs = list(db.scalars(select(Job).where(Job.project_id == project.id).order_by(Job.created_at)))
    datasets = list(db.scalars(select(DatasetExport).where(DatasetExport.project_id == project.id)
                               .order_by(DatasetExport.created_at)))
    models_used = sorted({m for (m,) in db.execute(select(SyntheticPair.model).where(
        SyntheticPair.project_id == project.id).distinct()).all() if m})
    engines = [
        {"name": s.display_name, "version": s.version, "available": s.available, "integrated": s.integrated,
         "mode": str(s.mode.value if hasattr(s.mode, "value") else s.mode)}
        for s in all_framework_statuses()
    ]
    return {
        "report_version": REPORT_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "app_version": get_settings().app_version,
        "project": {"id": project.id, "name": project.name, "description": project.description,
                    "training_objective": project.training_objective, "target_model": project.target_model,
                    "created_at": _iso(project.created_at)},
        "engines": engines,
        "sources": [
            {"file": f.original_filename, "format": f.format, "mime_type": f.mime_type, "size_bytes": f.size_bytes,
             "sha256": f.sha256, "status": f.status, "error": f.error, "documents": f.document_count,
             "uploaded_at": _iso(f.uploaded_at), "processed_at": _iso(f.processed_at),
             "extraction": _redact(f.extraction_info or {})}
            for f in files
        ],
        "jobs": [
            {"id": j.id, "type": j.job_type, "status": j.status, "message": j.message, "error": j.error,
             "created_at": _iso(j.created_at), "started_at": _iso(j.started_at), "finished_at": _iso(j.finished_at),
             "duration_seconds": round((j.finished_at - j.started_at).total_seconds(), 2)
             if j.started_at and j.finished_at else None,
             "app_version": j.app_version, "config_hash": j.config_hash, "config": _redact(j.config or {}),
             "stages": [{k: s.get(k) for k in ("name", "label", "status", "message", "started_at", "finished_at", "stats")}
                        for s in (j.stages or [])]}
            for j in jobs
        ],
        "synthetic": {"models": models_used},
        "datasets": [
            {"id": d.id, "name": d.name, "format": d.format, "target": d.target, "source": d.source,
             "rows": d.row_count, "splits": d.splits, "config_hash": d.config_hash, "config": _redact(d.config),
             "created_at": _iso(d.created_at), "warnings": (d.report or {}).get("warnings", []),
             "skipped": (d.report or {}).get("skipped", {}), "held_out": (d.report or {}).get("held_out"),
             "held_out_skipped": (d.report or {}).get("held_out_skipped", 0),
             "datasets_version": (d.report or {}).get("datasets_version")}
            for d in datasets
        ],
        "quality": project_quality(db, project.id),
    }


# --------------------------------------------------------------------------- #
# Markdown
# --------------------------------------------------------------------------- #

def _cell(value: Any) -> str:
    text = "" if value is None else str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    if not rows:
        return "_None._\n"
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def _size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024  # type: ignore[assignment]
    return str(n)


_JOB_LABELS = {"process": "Extraction", "curate": "Curation", "dataset": "Dataset build", "synthetic": "Synthetic generation"}


def render_markdown(report: dict[str, Any]) -> str:
    p, q = report["project"], report["quality"]
    t = q["totals"]
    out = [
        f"# Processing report: {p['name']}\n",
        f"Generated {report['generated_at']} by CorpusForge {report['app_version']} (report format v{report['report_version']}).",
        f"Project created {p['created_at']}; objective: {p['training_objective']}"
        + (f"; target model: {p['target_model']}" if p.get("target_model") else "") + ".\n",
        "## Summary\n",
        _table(["Stage", "Count"], [[s["stage"], f"{s['count']:,}"] for s in q["funnel"]]),
        f"Curation: {t['kept']:,} kept, {t['duplicates']:,} duplicates, {t['rejected']:,} rejected"
        + (f", {t['not_curated']:,} not curated" if t["not_curated"] else "")
        + f"; {t['lines_removed']:,} line(s) removed by cleaning; {t['kept_characters']:,} characters kept.\n",
        "## Findings\n",
        "\n".join(f"- **{f['severity'].upper()}: {f['title']}.** {f['detail']}" for f in q["findings"]) + "\n",
        "## Engines\n",
        _table(["Engine", "Version", "Status"],
               [[e["name"], e["version"] or "-", "integrated" if e["integrated"] and e["available"]
                 else "not installed" if e["integrated"] else "planned"] for e in report["engines"]]),
        "## Sources\n",
        _table(["File", "Format", "Size", "SHA-256", "Status", "Documents"],
               [[s["file"], s["format"], _size(s["size_bytes"]), f"`{s['sha256'][:16]}…`",
                 s["status"] + (f" ({s['error']})" if s["error"] else ""), s["documents"]] for s in report["sources"]]),
        "## Jobs\n",
        "Each job stores its full configuration; identical configuration hashes mean identical settings.\n",
        _table(["When", "Job", "Status", "Duration", "Config hash", "Result"],
               [[(j["started_at"] or j["created_at"] or "")[:19].replace("T", " "), _JOB_LABELS.get(j["type"], j["type"]),
                 j["status"], f"{j['duration_seconds']:.1f} s" if j["duration_seconds"] is not None else "-",
                 f"`{(j['config_hash'] or '')[:12]}`", j["error"] or j["message"] or ""] for j in report["jobs"]]),
    ]
    if q["rejected_by_rule"]:
        out += ["## Rejections by rule\n",
                _table(["Rule", "Documents"], [[r["label"], r["count"]] for r in q["rejected_by_rule"]])]
    if q["languages"]:
        out += ["## Languages (kept documents)\n",
                _table(["Language", "Documents", "Mean confidence"],
                       [[x["language"], x["count"], x["mean_score"]] for x in q["languages"]])]
    syn = q["synthetic"]
    if syn["by_status"]:
        out += ["## Synthetic pairs\n",
                f"Model(s): {', '.join(report['synthetic']['models']) or '-'}. "
                + ", ".join(f"{n} {s}" for s, n in sorted(syn["by_status"].items()))
                + (f"; mean judge score {syn['mean_rating']}/10 over {syn['rated']} rated." if syn["rated"] else ".") + "\n"]
    out += ["## Datasets\n",
            _table(["Name", "Format", "Target", "Rows", "Splits", "Config hash", "Held out"],
                   [[d["name"], d["format"], d["target"], d["rows"],
                     ", ".join(f"{k} {v.get('rows', 0)}" for k, v in (d["splits"] or {}).items() if v.get("rows")),
                     f"`{d['config_hash'][:12]}`",
                     (f"{len(d['held_out']['document_ids'])} docs, {len(d['held_out']['pair_ids'])} pairs"
                      if d.get("held_out") else (f"{d['held_out_skipped']} rows left out" if d["held_out_skipped"] else "-"))]
                    for d in report["datasets"]])]
    out += ["---\n", "The JSON version of this report has every job's full configuration for exact reproduction."]
    return "\n".join(out) + "\n"


def report_json(report: dict[str, Any]) -> str:
    return json.dumps(report, indent=2, ensure_ascii=False, default=str)
