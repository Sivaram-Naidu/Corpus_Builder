"""Upload ingestion: stream to a temp file with a size cap, hash, validate,
then move into immutable raw storage and record a SourceFile row."""

from __future__ import annotations

import hashlib
import logging
import threading
from pathlib import Path

from fastapi import UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.core.config import Settings
from app.core.enums import FileStatus
from app.core.exceptions import FileRejected
from app.models import Project, SourceFile
from app.services.ingestion.validator import sniff_file, validate_declared_mime, validate_extension
from app.services.storage import StorageBackend, raw_file_key
from app.utils.filenames import format_bytes, sanitize_display_filename
from app.utils.ids import new_id

logger = logging.getLogger(__name__)

UPLOAD_CHUNK = 1024 * 1024


async def ingest_upload(
    db: Session,
    project: Project,
    upload: UploadFile,
    *,
    storage: StorageBackend,
    settings: Settings,
) -> SourceFile:
    filename = sanitize_display_filename(upload.filename)
    extension, fmt = validate_extension(filename)
    validate_declared_mime(fmt, upload.content_type)

    file_id = new_id()
    settings.tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = settings.tmp_dir / f"{file_id}.upload"
    digest = hashlib.sha256()
    size = 0
    try:
        with open(tmp_path, "wb") as out:
            while chunk := await upload.read(UPLOAD_CHUNK):
                size += len(chunk)
                if size > settings.max_file_bytes:
                    raise FileRejected(
                        f"File exceeds the maximum size of {format_bytes(settings.max_file_bytes)}."
                    )
                digest.update(chunk)
                out.write(chunk)

        result = await run_in_threadpool(sniff_file, tmp_path, fmt, settings)
        # Database and storage work is blocking: keep it off the event loop.
        return await run_in_threadpool(
            _store_upload, db, project, storage, tmp_path,
            file_id=file_id, filename=filename, extension=extension, fmt=fmt,
            declared_mime=upload.content_type, size=size, sha256=digest.hexdigest(), result=result,
        )
    finally:
        tmp_path.unlink(missing_ok=True)


# Serialises the duplicate check and the insert, so two simultaneous uploads of
# the same content can't both be accepted.
_STORE_LOCK = threading.Lock()


def _store_upload(
    db: Session,
    project: Project,
    storage: StorageBackend,
    tmp_path: Path,
    *,
    file_id: str,
    filename: str,
    extension: str,
    fmt: str,
    declared_mime: str | None,
    size: int,
    sha256: str,
    result,
) -> SourceFile:
    with _STORE_LOCK:
        duplicate = db.scalar(
            select(SourceFile).where(
                SourceFile.project_id == project.id, SourceFile.sha256 == sha256
            )
        )
        if duplicate is not None:
            raise FileRejected(
                f"Identical content was already uploaded to this project as "
                f"'{duplicate.original_filename}'."
            )

        key = raw_file_key(project.id, file_id, extension)
        storage.put_file(key, tmp_path, read_only=True)

        source = SourceFile(
            id=file_id,
            project_id=project.id,
            original_filename=filename,
            extension=extension,
            format=fmt,
            declared_mime_type=declared_mime,
            mime_type=result.mime_type,
            encoding=result.encoding,
            size_bytes=size,
            sha256=sha256,
            storage_key=key,
            status=FileStatus.UPLOADED,
            extraction_info={"validation": result.details} if result.details else {},
        )
        db.add(source)
        db.commit()
    logger.info("Stored upload %s (%s, %d bytes) as %s", filename, fmt, size, key)
    return source
