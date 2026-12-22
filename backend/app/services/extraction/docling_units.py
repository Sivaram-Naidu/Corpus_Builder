"""Extractor over units already produced by the Docling adapter.

Docling runs once per job for all PDF/DOCX files (see the pipeline runner);
this extractor then streams that file's converted units into the common
extraction path (IDs, language detection, provenance, JSONL + index rows)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from app.core.exceptions import ExtractionError
from app.integrations.docling_adapter import DoclingFileResult
from app.schemas.pipeline import ExtractionOptions
from app.services.extraction.base import BaseExtractor, ExtractedUnit


class DoclingUnitsExtractor(BaseExtractor):
    name = "docling"
    formats = ("pdf", "docx")

    def __init__(self, options: ExtractionOptions, result: DoclingFileResult, version: str | None) -> None:
        super().__init__(options)
        self.result = result
        self.version = version or "unknown"  # type: ignore[misc]
        for warning in result.warnings:
            self.warn(warning)

    def extract(self, path: Path) -> Iterator[ExtractedUnit]:  # path: the raw file (unused)
        if not self.result.ok or self.result.output_path is None:
            raise ExtractionError(self.result.error or "Docling conversion failed.")
        try:
            with open(self.result.output_path, encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    unit = json.loads(line)
                    yield ExtractedUnit(
                        content=unit["content"],
                        metadata=unit.get("metadata") or {},
                        title=unit.get("title"),
                    )
        finally:
            self.result.output_path.unlink(missing_ok=True)
