"""JSON and JSONL extraction.

JSON: a top-level array (or an object holding a records array such as
"data"/"records"/"items") becomes one document per record; any other value
becomes a single document. JSONL is streamed line by line; invalid lines are
skipped and reported with line numbers."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.core.exceptions import ExtractionError
from app.services.extraction.base import BaseExtractor, ExtractedUnit
from app.services.extraction.records import record_to_unit
from app.utils.filenames import format_bytes
from app.utils.text import detect_encoding

RECORD_CONTAINER_KEYS = (
    "data", "records", "items", "rows", "examples", "documents", "entries", "samples", "conversations",
)


def _locate_records(data: Any) -> tuple[list[Any] | None, str]:
    if isinstance(data, list):
        return data, "$"
    if isinstance(data, dict):
        for key in RECORD_CONTAINER_KEYS:
            if isinstance(data.get(key), list):
                return data[key], f"$.{key}"
    return None, "$"


class JsonExtractor(BaseExtractor):
    name = "json"
    version = "1.0.0"
    formats = ("json",)

    def extract(self, path: Path) -> Iterator[ExtractedUnit]:
        limit = get_settings().max_json_file_bytes
        size = path.stat().st_size
        if size > limit:
            raise ExtractionError(
                f"JSON file is {format_bytes(size)}; JSON files over {format_bytes(limit)} cannot be "
                "parsed safely in memory. Convert it to JSONL (one record per line) for streaming."
            )
        raw = path.read_bytes()
        encoding = detect_encoding(raw[:65536])
        try:
            data = json.loads(raw.decode(encoding))
        except UnicodeDecodeError as exc:
            raise ExtractionError(f"JSON file is not valid {encoding} text ({exc}).") from exc
        except json.JSONDecodeError as exc:
            raise ExtractionError(
                f"Invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}."
            ) from exc
        del raw

        records, json_path = _locate_records(data)
        if records is None:
            unit = record_to_unit(data, self.options.json_text_field, {"json_path": json_path})
            if unit is not None:
                yield unit
            return

        missing_field = 0
        for index, record in enumerate(records):
            unit = record_to_unit(
                record, self.options.json_text_field, {"json_path": json_path, "record_index": index}
            )
            if unit is None:
                continue
            if self.options.json_text_field and isinstance(record, dict) and unit.metadata.get("text_field") is None:
                missing_field += 1
            yield unit
        if missing_field:
            self.warn(
                f"{missing_field} record(s) had no string field '{self.options.json_text_field}'; "
                "they were kept as serialised JSON."
            )


class JsonlExtractor(BaseExtractor):
    name = "jsonl"
    version = "1.0.0"
    formats = ("jsonl",)

    def extract(self, path: Path) -> Iterator[ExtractedUnit]:
        with open(path, "rb") as fh:
            encoding = detect_encoding(fh.read(65536))
        bad_lines: list[int] = []
        missing_field = 0
        with open(path, encoding=encoding, errors="replace") as fh:
            for line_number, line in enumerate(fh, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    record = json.loads(stripped)
                except json.JSONDecodeError:
                    bad_lines.append(line_number)
                    continue
                unit = record_to_unit(record, self.options.json_text_field, {"line_number": line_number})
                if unit is None:
                    continue
                if self.options.json_text_field and isinstance(record, dict) and unit.metadata.get("text_field") is None:
                    missing_field += 1
                yield unit
        if bad_lines:
            shown = ", ".join(str(n) for n in bad_lines[:10])
            more = f" (and {len(bad_lines) - 10} more)" if len(bad_lines) > 10 else ""
            self.warn(f"Skipped {len(bad_lines)} invalid JSON line(s): line {shown}{more}.")
        if missing_field:
            self.warn(
                f"{missing_field} record(s) had no string field '{self.options.json_text_field}'; "
                "they were kept as serialised JSON."
            )
