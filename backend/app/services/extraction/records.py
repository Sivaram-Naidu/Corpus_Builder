"""Helpers shared by the tabular (CSV/XLSX) and record (JSON/JSONL) extractors."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Sequence
from datetime import date, datetime, time
from typing import Any

from app.core.exceptions import ExtractionError
from app.schemas.pipeline import ExtractionOptions
from app.services.extraction.base import ExtractedUnit
from app.utils.sft_fields import looks_like_sft
from app.utils.text import render_markdown_table

TEXT_FIELD_CANDIDATES = ("text", "content", "body", "document", "article", "passage", "paragraph")
TITLE_FIELD_CANDIDATES = ("title", "name", "heading", "subject")


def cell_to_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def normalize_header(header: Sequence[Any]) -> list[str]:
    names: list[str] = []
    seen: dict[str, int] = {}
    for i, raw in enumerate(header):
        name = cell_to_str(raw).strip() or f"column_{i + 1}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 1
        names.append(name)
    return names


def choose_text_column(header: Sequence[str], explicit: str | None) -> str | None:
    if explicit:
        if explicit in header:
            return explicit
        raise ExtractionError(
            f"Text column '{explicit}' not found. Available columns: {', '.join(header)}."
        )
    lowered = {h.strip().lower(): h for h in header}
    for candidate in TEXT_FIELD_CANDIDATES:
        if candidate in lowered:
            return lowered[candidate]
    return None


def _title_from(record: dict[str, Any]) -> str | None:
    lowered = {str(k).lower(): v for k, v in record.items()}
    for candidate in TITLE_FIELD_CANDIDATES:
        value = lowered.get(candidate)
        if isinstance(value, str) and value.strip():
            return value.strip()[:500]
    return None


def tabular_units(
    header_raw: Sequence[Any],
    rows: Iterable[tuple[int, list[str]]],
    options: ExtractionOptions,
    base_meta: dict[str, Any],
    title_prefix: str | None = None,
) -> Iterator[ExtractedUnit]:
    """Turn (row_number, values) pairs into units according to tabular_mode."""
    header = normalize_header(header_raw)
    text_column = choose_text_column(header, options.text_column)
    mode = options.tabular_mode
    if mode == "auto":
        # One record per row when rows are documents (a text column) or
        # instruction-tuning pairs (e.g. question/answer columns); else tables.
        mode = "rows" if text_column or looks_like_sft(header) else "table"

    if mode == "rows":
        for row_number, values in rows:
            if len(values) > len(header):
                header.extend(f"column_{i + 1}" for i in range(len(header), len(values)))
            values = values + [""] * (len(header) - len(values))
            record = dict(zip(header, values, strict=True))
            if not any(v.strip() for v in values):
                continue
            if text_column:
                content = record[text_column]
            else:
                content = "\n".join(f"{k}: {v}" for k, v in record.items() if v.strip())
            yield ExtractedUnit(
                content=content,
                metadata={
                    **base_meta,
                    "row_number": row_number,
                    "text_column": text_column,
                    "columns": header,
                    "record": record,
                },
                title=_title_from(record) or title_prefix,
            )
        return

    # Table mode: chunks of rows rendered as markdown tables with the header repeated.
    chunk: list[list[str]] = []
    first_row: int | None = None
    last_row = 0
    for row_number, values in rows:
        if not any(v.strip() for v in values):
            continue
        if first_row is None:
            first_row = row_number
        chunk.append(values)
        last_row = row_number
        if len(chunk) >= options.table_rows_per_document:
            yield _table_unit(header, chunk, first_row, last_row, base_meta, title_prefix)
            chunk, first_row = [], None
    if chunk and first_row is not None:
        yield _table_unit(header, chunk, first_row, last_row, base_meta, title_prefix)


def _table_unit(
    header: list[str],
    rows: list[list[str]],
    first_row: int,
    last_row: int,
    base_meta: dict[str, Any],
    title: str | None,
) -> ExtractedUnit:
    return ExtractedUnit(
        content=render_markdown_table(header, rows),
        metadata={
            **base_meta,
            "row_start": first_row,
            "row_end": last_row,
            "row_count": len(rows),
            "columns": header,
        },
        title=title,
    )


def record_to_unit(
    record: Any, text_field: str | None, base_meta: dict[str, Any]
) -> ExtractedUnit | None:
    """One JSON value -> one unit. Structured records are kept verbatim in
    metadata['record'] so later stages (SFT/DPO/eval import) can use the fields."""
    if record is None:
        return None
    if isinstance(record, str):
        return ExtractedUnit(content=record, metadata=dict(base_meta))
    if isinstance(record, dict):
        field_name: str | None = None
        if text_field:
            if isinstance(record.get(text_field), str):
                field_name = text_field
        else:
            lowered = {str(k).lower(): k for k in record}
            for candidate in TEXT_FIELD_CANDIDATES:
                key = lowered.get(candidate)
                if key is not None and isinstance(record[key], str):
                    field_name = key
                    break
        content = (
            record[field_name]
            if field_name
            else json.dumps(record, ensure_ascii=False, indent=2)
        )
        return ExtractedUnit(
            content=content,
            metadata={**base_meta, "text_field": field_name, "record": record},
            title=_title_from(record),
        )
    if isinstance(record, (int, float, bool)):
        return ExtractedUnit(content=str(record), metadata=dict(base_meta))
    return ExtractedUnit(
        content=json.dumps(record, ensure_ascii=False, indent=2),
        metadata={**base_meta, "record": record},
    )
