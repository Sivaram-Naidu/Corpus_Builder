"""Filename sanitisation. Original names are kept for display/provenance only;
files are always stored under server-generated keys."""

from __future__ import annotations

import os
import re
import unicodedata

from app.core.exceptions import FileRejected

_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
MAX_FILENAME_LENGTH = 255


def sanitize_display_filename(name: str | None) -> str:
    if not name:
        raise FileRejected("Uploaded file has no filename.")
    # Drop any client-supplied directory components (both separators).
    name = name.replace("\\", "/").split("/")[-1]
    name = _CONTROL_CHARS.sub("", unicodedata.normalize("NFC", name)).strip()
    if not name or name in {".", ".."}:
        raise FileRejected("Uploaded file has an invalid filename.")
    if len(name) > MAX_FILENAME_LENGTH:
        stem, ext = os.path.splitext(name)
        name = stem[: MAX_FILENAME_LENGTH - len(ext)] + ext
    return name


def format_bytes(num: int) -> str:
    size = float(num)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"
