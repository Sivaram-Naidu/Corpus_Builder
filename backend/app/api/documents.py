from __future__ import annotations

import logging

from fastapi import APIRouter, Depends
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.core.exceptions import NotFoundError, StorageError
from app.database.session import get_db
from app.models import Document, DocumentCuration, SourceFile
from app.schemas.document import CurationInfo, DocumentDetail, DocumentSummary, ExtractedDocument
from app.services.extraction.service import read_document_record
from app.services.storage import get_storage

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["documents"])


def document_summary(
    doc: Document, source_filename: str, curation: CurationInfo | None = None
) -> DocumentSummary:
    return DocumentSummary(
        id=doc.id,
        project_id=doc.project_id,
        source_file_id=doc.source_file_id,
        source_file=source_filename,
        job_id=doc.job_id,
        sequence=doc.sequence,
        format=doc.format,
        title=doc.title,
        char_count=doc.char_count,
        word_count=doc.word_count,
        language=doc.language,
        language_confidence=doc.language_confidence,
        page_start=doc.page_start,
        page_end=doc.page_end,
        preview=doc.preview,
        metadata=doc.meta or {},
        created_at=doc.created_at,
        curation=curation,
    )


@router.get("/{document_id}", response_model=DocumentDetail)
def get_document(document_id: str, db: Session = Depends(get_db)) -> DocumentDetail:
    doc = db.get(Document, document_id)
    if doc is None:
        raise NotFoundError(f"Document {document_id} not found.")
    from app.api.curation import curation_info, rule_labels_for_jobs

    storage = get_storage()
    source = db.get(SourceFile, doc.source_file_id)
    record = read_document_record(storage, doc)
    row = db.get(DocumentCuration, doc.id)
    info = curation_info(row, rule_labels_for_jobs(db, [row.job_id] if row else []))
    summary = document_summary(doc, source.original_filename if source else record.source_file, info)
    cleaned: ExtractedDocument | None = None
    if row is not None:
        try:
            with storage.open_read(row.storage_key) as fh:
                fh.seek(row.byte_offset)
                cleaned = ExtractedDocument.model_validate_json(fh.read(row.byte_length))
        except (StorageError, OSError, ValidationError):
            # The curated artifact is gone or unreadable: still show the document.
            logger.warning("Curated record for %s unavailable at %s", doc.id, row.storage_key, exc_info=True)
            cleaned = None
    return DocumentDetail(
        **summary.model_dump(),
        content=record.content,
        full_metadata=record.metadata,
        provenance=record.provenance,
        cleaned_content=cleaned.content if cleaned else None,
        curation_details=cleaned.metadata.get("curation") if cleaned else None,
    )
