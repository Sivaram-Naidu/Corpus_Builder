"""File validation: extension allow-list, declared MIME sanity check, and
content sniffing (magic bytes, ZIP container inspection, binary detection)."""

from __future__ import annotations

import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.core.config import Settings
from app.core.exceptions import FileRejected
from app.services.ingestion.file_types import (
    ACCEPTED_DECLARED_MIME,
    CANONICAL_MIME,
    EXTENSION_FORMATS,
    GENERIC_MIME,
    TEXT_FORMATS,
)
from app.utils.filenames import format_bytes
from app.utils.text import bom_encoding, detect_encoding

SNIFF_BYTES = 64 * 1024

_BINARY_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"MZ", "a Windows executable"),
    (b"\x7fELF", "an ELF executable"),
    (b"\xca\xfe\xba\xbe", "a Mach-O/Java binary"),
    (b"\xcf\xfa\xed\xfe", "a Mach-O binary"),
    (b"PK\x03\x04", "a ZIP archive"),
    (b"%PDF", "a PDF document"),
    (b"\x89PNG", "a PNG image"),
    (b"GIF8", "a GIF image"),
    (b"\xff\xd8\xff", "a JPEG image"),
    (b"\xd0\xcf\x11\xe0", "a legacy Office (OLE) file"),
    (b"Rar!", "a RAR archive"),
    (b"\x1f\x8b", "a gzip archive"),
    (b"7z\xbc\xaf", "a 7z archive"),
)

_OOXML_REQUIRED_MEMBER = {"docx": "word/document.xml", "xlsx": "xl/workbook.xml"}


@dataclass
class ValidationResult:
    format: str
    mime_type: str
    encoding: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


def supported_extensions() -> list[str]:
    return sorted(EXTENSION_FORMATS)


def validate_extension(filename: str) -> tuple[str, str]:
    """Return (extension, format) or raise FileRejected."""
    ext = Path(filename).suffix.lower()
    fmt = EXTENSION_FORMATS.get(ext)
    if fmt is None:
        shown = ext or "(no extension)"
        raise FileRejected(
            f"Unsupported file type {shown}. Supported: {', '.join(supported_extensions())}."
        )
    return ext, fmt


def validate_declared_mime(fmt: str, declared: str | None) -> None:
    base = (declared or "").split(";")[0].strip().lower()
    if base in GENERIC_MIME or base in ACCEPTED_DECLARED_MIME[fmt]:
        return
    raise FileRejected(
        f"Declared content type '{base}' does not match a .{fmt} file. "
        "The file may be mislabelled or renamed."
    )


def sniff_file(path: Path, fmt: str, settings: Settings) -> ValidationResult:
    size = path.stat().st_size
    if size == 0:
        raise FileRejected("File is empty.")
    with open(path, "rb") as fh:
        head = fh.read(SNIFF_BYTES)

    if fmt == "pdf":
        if b"%PDF-" not in head[:1024]:
            raise FileRejected("File does not look like a valid PDF (missing %PDF header).")
        return ValidationResult(fmt, CANONICAL_MIME[fmt])

    if fmt in _OOXML_REQUIRED_MEMBER:
        if head.startswith(b"\xd0\xcf\x11\xe0"):
            raise FileRejected(
                f"File is a password-protected Office document or a legacy "
                f"{'.doc' if fmt == 'docx' else '.xls'} file renamed to .{fmt}. "
                "Remove the password or re-save it in the modern format."
            )
        if not head.startswith(b"PK\x03\x04"):
            raise FileRejected(f"File is not a valid .{fmt} document (not an Office Open XML container).")
        details = _inspect_zip(path, fmt, size, settings)
        return ValidationResult(fmt, CANONICAL_MIME[fmt], details=details)

    if fmt in TEXT_FORMATS:
        encoding = _sniff_text(head, fmt)
        return ValidationResult(fmt, CANONICAL_MIME[fmt], encoding=encoding)

    raise FileRejected(f"No validator for format {fmt}.")  # pragma: no cover


def _sniff_text(head: bytes, fmt: str) -> str:
    bom = bom_encoding(head)
    if bom is None:
        for signature, description in _BINARY_SIGNATURES:
            if head.startswith(signature):
                raise FileRejected(f"File content looks like {description}, not a .{fmt} file.")
        if b"\x00" in head:
            raise FileRejected(f"File contains binary data and is not a valid .{fmt} text file.")
    return bom or detect_encoding(head)


def _inspect_zip(path: Path, fmt: str, size: int, settings: Settings) -> dict[str, Any]:
    try:
        with zipfile.ZipFile(path) as zf:
            infos = zf.infolist()
    except zipfile.BadZipFile as exc:
        raise FileRejected(f"File is corrupted (invalid ZIP container): {exc}.") from exc

    names = {info.filename for info in infos}
    required = _OOXML_REQUIRED_MEMBER[fmt]
    if required not in names:
        raise FileRejected(f"File is not a valid .{fmt} document (missing {required}).")
    if any(info.flag_bits & 0x1 for info in infos):
        raise FileRejected("File contains encrypted entries and cannot be processed.")

    uncompressed = sum(info.file_size for info in infos)
    compressed = max(sum(info.compress_size for info in infos), 1)
    if uncompressed > settings.max_zip_uncompressed_bytes:
        raise FileRejected(
            f"Document expands to {format_bytes(uncompressed)}, above the "
            f"{format_bytes(settings.max_zip_uncompressed_bytes)} safety limit."
        )
    ratio = uncompressed / compressed
    if ratio > settings.max_zip_compression_ratio and uncompressed > 10 * 1024**2:
        raise FileRejected(
            f"Suspicious compression ratio ({ratio:.0f}:1); file rejected as a possible zip bomb."
        )
    return {"zip_entries": len(infos), "uncompressed_bytes": uncompressed}
