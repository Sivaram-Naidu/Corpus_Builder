"""Runs an extractor over one stored source file and persists the results.

Output: one JSONL artifact per source file (the common internal schema, plus
provenance), and lightweight Document index rows in SQLite addressing each
record by byte offset. Old results for the file are replaced only once the new
extraction has fully succeeded."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy import delete, insert, select
from sqlalchemy.orm import Session

from app.core.exceptions import ExtractionError
from app.models import Document, DocumentCuration, SourceFile
from app.schemas.document import ExtractedDocument
from app.schemas.pipeline import ExtractionOptions
from app.services.extraction.base import BaseExtractor, ExtractedUnit
from app.services.extraction.registry import get_extractor
from app.services.storage import StorageBackend, extraction_key
from app.utils.ids import make_document_id, new_id, utcnow
from app.utils.text import detect_language, make_preview, split_long_text, word_count

logger = logging.getLogger(__name__)

# Bulky metadata stays in the JSONL artifact only, not in the DB index.
_DB_METADATA_EXCLUDE = {"record", "pages", "outline", "headings", "front_matter", "columns"}
_INSERT_BATCH = 1000


@dataclass
class FileExtractionResult:
    extractor: str
    extractor_version: str
    output_key: str
    document_count: int = 0
    total_chars: int = 0
    skipped_empty: int = 0
    warnings: list[str] = field(default_factory=list)
    languages: dict[str, int] = field(default_factory=dict)

    def as_info(self) -> dict[str, Any]:
        return {
            "extractor": self.extractor,
            "extractor_version": self.extractor_version,
            "output_key": self.output_key,
            "document_count": self.document_count,
            "total_chars": self.total_chars,
            "skipped_empty": self.skipped_empty,
            "warnings": self.warnings,
            "languages": self.languages,
        }


def _iter_units(extractor: BaseExtractor, path: Path, max_chars: int) -> Iterator[ExtractedUnit]:
    """Apply the generic no-truncation splitter to any unit that is still too long."""
    for unit in extractor.extract(path):
        if len(unit.content) <= max_chars or "pages" in unit.metadata:
            yield unit
            continue
        parts = list(split_long_text(unit.content, max_chars))
        for index, part in enumerate(parts):
            yield ExtractedUnit(
                content=part,
                metadata={**unit.metadata, "split_part": index, "split_parts": len(parts)},
                title=unit.title,
            )


def extract_source_file(
    db: Session,
    source: SourceFile,
    options: ExtractionOptions,
    *,
    storage: StorageBackend,
    job_id: str | None,
    config_hash: str,
    extractor: BaseExtractor | None = None,
) -> FileExtractionResult:
    extractor = extractor or get_extractor(source.format, options)
    out_key = extraction_key(source.project_id, source.id, job_id or new_id())
    result = FileExtractionResult(extractor.name, extractor.version, out_key)
    languages: Counter[str] = Counter()
    rows: list[dict[str, Any]] = []
    now = utcnow()

    with storage.local_path(source.storage_key) as path, storage.open_write(out_key) as out:
        for unit in _iter_units(extractor, path, options.max_document_chars):
            content = unit.content
            if not content.strip():
                result.skipped_empty += 1
                continue
            sequence = result.document_count
            doc_id = make_document_id(source.id, extractor.name, sequence)
            language, confidence = (
                detect_language(content) if options.detect_language else (None, None)
            )
            if language:
                languages[language] += 1

            metadata = {
                **unit.metadata,
                "source_type": "uploaded_document",
                "language": language,
                "language_confidence": confidence,
            }
            if unit.title and "title" not in metadata:
                metadata["title"] = unit.title
            record = ExtractedDocument(
                document_id=doc_id,
                source_file=source.original_filename,
                content=content,
                format=source.format,
                metadata=metadata,
                provenance={
                    "project_id": source.project_id,
                    "source_file_id": source.id,
                    "source_sha256": source.sha256,
                    "source_storage_key": source.storage_key,
                    "extractor": extractor.name,
                    "extractor_version": extractor.version,
                    "extraction_config_hash": config_hash,
                    "job_id": job_id,
                    "sequence": sequence,
                    "extracted_at": now.isoformat(),
                },
            )
            line = (record.model_dump_json() + "\n").encode("utf-8")
            offset = out.tell()
            out.write(line)

            rows.append({
                "id": doc_id,
                "project_id": source.project_id,
                "source_file_id": source.id,
                "job_id": job_id,
                "sequence": sequence,
                "format": source.format,
                "title": (unit.title or "")[:500] or None,
                "char_count": len(content),
                "word_count": word_count(content),
                "language": language,
                "language_confidence": confidence,
                "page_start": unit.metadata.get("page_start"),
                "page_end": unit.metadata.get("page_end"),
                "preview": make_preview(content),
                "meta": {k: v for k, v in metadata.items() if k not in _DB_METADATA_EXCLUDE},
                "storage_key": out_key,
                "byte_offset": offset,
                "byte_length": len(line),
                "created_at": now,
            })
            result.document_count += 1
            result.total_chars += len(content)

        result.warnings = list(extractor.warnings)
        if result.document_count == 0:
            hint = " ".join(extractor.warnings[:3])
            raise ExtractionError(
                "No text content could be extracted from this file." + (f" {hint}" if hint else "")
            )

    result.languages = dict(languages.most_common())
    # Swap the index rows for this file in one short transaction (caller commits).
    old_ids = select(Document.id).where(Document.source_file_id == source.id).scalar_subquery()
    # Verdicts of this file's old documents go with them (FK cascade). Documents
    # elsewhere marked as *duplicates of* them lose their verdict too: their
    # original is no longer curated, so they must be judged again, not stay
    # excluded from the kept set.
    db.execute(delete(DocumentCuration).where(DocumentCuration.duplicate_of.in_(old_ids)))
    db.execute(delete(Document).where(Document.source_file_id == source.id))
    for start in range(0, len(rows), _INSERT_BATCH):
        db.execute(insert(Document), rows[start : start + _INSERT_BATCH])
    logger.info(
        "Extracted %d document(s), %d chars from %s with %s",
        result.document_count, result.total_chars, source.original_filename, extractor.name,
    )
    return result


def remove_stale_extraction_artifacts(db: Session, storage: StorageBackend, source: SourceFile) -> None:
    """Best effort, after the caller committed: delete this file's extraction
    artifacts that no index row points to (older runs, or a run that failed)."""
    live = set(db.scalars(select(Document.storage_key).where(Document.source_file_id == source.id).distinct()))
    for key in list(storage.iter_keys(f"projects/{source.project_id}/extracted/")):
        name = key.rsplit("/", 1)[-1]
        if key in live or not (name == f"{source.id}.jsonl" or name.startswith(f"{source.id}.")):
            continue
        try:
            storage.delete(key)
        except OSError as exc:
            logger.warning("Could not remove stale extraction artifact %s: %s", key, exc)


def read_document_record(storage: StorageBackend, document: Document) -> ExtractedDocument:
    with storage.open_read(document.storage_key) as fh:
        fh.seek(document.byte_offset)
        raw = fh.read(document.byte_length)
    return ExtractedDocument.model_validate_json(raw)
