"""Storage abstraction. Everything is addressed by a relative, '/'-separated
key so a different backend (e.g. S3) can be swapped in without touching callers."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import AbstractContextManager
from pathlib import Path
from typing import BinaryIO

from app.core.exceptions import StorageError

_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-/]*$")


def validate_key(key: str) -> str:
    """Reject anything that could escape the storage root."""
    if not key or len(key) > 512 or not _KEY_RE.match(key):
        raise StorageError(f"Invalid storage key: {key!r}")
    parts = key.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise StorageError(f"Invalid storage key: {key!r}")
    return key


class StorageBackend(ABC):
    @abstractmethod
    def put_file(self, key: str, source: Path, *, read_only: bool = False) -> None:
        """Move a local file into storage. Never overwrites an existing key."""

    @abstractmethod
    def open_read(self, key: str) -> AbstractContextManager[BinaryIO]:
        ...

    @abstractmethod
    def open_write(self, key: str) -> AbstractContextManager[BinaryIO]:
        """Atomic write: the object only appears (or is replaced) if the block
        exits without an exception."""

    @abstractmethod
    def local_path(self, key: str) -> AbstractContextManager[Path]:
        """A local filesystem path for libraries that need one (remote
        backends would download to a temp file)."""

    @abstractmethod
    def exists(self, key: str) -> bool:
        ...

    @abstractmethod
    def size(self, key: str) -> int:
        ...

    @abstractmethod
    def iter_keys(self, prefix: str) -> Iterator[str]:
        ...

    @abstractmethod
    def delete(self, key: str) -> None:
        """Remove an object if it exists (used for superseded derived artifacts,
        never for raw uploads)."""
