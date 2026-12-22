"""Local filesystem storage backend."""

from __future__ import annotations

import os
import shutil
import stat
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

from app.core.exceptions import StorageError
from app.services.storage.base import StorageBackend, validate_key
from app.utils.ids import new_id

# On Windows a file another thread has open (e.g. a document being read for the
# API) cannot be replaced or deleted. Readers hold files for milliseconds, so a
# short retry turns a spurious failure into a brief wait.
_RETRY_DELAYS = (0.05, 0.1, 0.2, 0.4, 0.5, 0.75) if os.name == "nt" else ()


def _with_retry(action, *args) -> None:
    for delay in _RETRY_DELAYS:
        try:
            return action(*args)
        except PermissionError:
            time.sleep(delay)
    return action(*args)


class LocalStorage(StorageBackend):
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _resolve(self, key: str) -> Path:
        validate_key(key)
        path = (self.root / key).resolve()
        if not path.is_relative_to(self.root):
            raise StorageError(f"Storage key escapes the storage root: {key!r}")
        return path

    def put_file(self, key: str, source: Path, *, read_only: bool = False) -> None:
        dest = self._resolve(key)
        if dest.exists():
            raise StorageError(f"Refusing to overwrite existing object: {key}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), dest)
        if read_only:
            os.chmod(dest, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)

    @contextmanager
    def open_read(self, key: str) -> Iterator[BinaryIO]:
        path = self._resolve(key)
        if not path.is_file():
            raise StorageError(f"Object not found: {key}")
        with open(path, "rb") as fh:
            yield fh

    @contextmanager
    def open_write(self, key: str) -> Iterator[BinaryIO]:
        dest = self._resolve(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f".{dest.name}.{new_id()}.tmp")
        try:
            with open(tmp, "wb") as fh:
                yield fh
            _with_retry(os.replace, tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)

    @contextmanager
    def local_path(self, key: str) -> Iterator[Path]:
        path = self._resolve(key)
        if not path.is_file():
            raise StorageError(f"Object not found: {key}")
        yield path

    def exists(self, key: str) -> bool:
        return self._resolve(key).is_file()

    def size(self, key: str) -> int:
        return self._resolve(key).stat().st_size

    def iter_keys(self, prefix: str) -> Iterator[str]:
        base = self._resolve(prefix.rstrip("/"))
        if not base.exists():
            return
        for path in sorted(base.rglob("*")):
            if path.is_file() and not path.name.endswith(".tmp"):
                yield path.relative_to(self.root).as_posix()

    def delete(self, key: str) -> None:
        path = self._resolve(key)
        if "/raw/" in f"/{key}":
            raise ValueError("Raw uploads are immutable and cannot be deleted through storage.delete().")
        _with_retry(path.unlink, True)
