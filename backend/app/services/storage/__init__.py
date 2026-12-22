from __future__ import annotations

from functools import lru_cache

from app.core.config import get_settings
from app.services.storage.base import StorageBackend
from app.services.storage.local import LocalStorage


@lru_cache
def get_storage() -> StorageBackend:
    return LocalStorage(get_settings().storage_root)


def raw_file_key(project_id: str, file_id: str, extension: str) -> str:
    return f"projects/{project_id}/raw/{file_id}{extension}"


def extraction_key(project_id: str, file_id: str, version: str) -> str:
    """One artifact per extraction run (`version` = job id), so a run never
    rewrites a file that the live index rows still point into."""
    return f"projects/{project_id}/extracted/{file_id}.{version}.jsonl"


def curation_key(project_id: str, job_id: str) -> str:
    return f"projects/{project_id}/curated/{job_id}.jsonl"


__all__ = ["LocalStorage", "StorageBackend", "curation_key", "extraction_key", "get_storage", "raw_file_key"]
