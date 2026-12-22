"""Identifier and timestamp helpers."""

from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timezone


def new_id() -> str:
    return uuid.uuid4().hex


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def make_document_id(source_file_id: str, extractor: str, sequence: int) -> str:
    """Deterministic document id: re-extracting the same upload with the same
    extractor yields the same ids, which keeps lineage stable across re-runs."""
    raw = f"{source_file_id}:{extractor}:{sequence}".encode()
    return "doc_" + hashlib.sha256(raw).hexdigest()[:24]
