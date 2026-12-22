"""Supported formats, extension mapping and acceptable declared MIME types."""

from __future__ import annotations

EXTENSION_FORMATS: dict[str, str] = {
    ".txt": "txt",
    ".pdf": "pdf",
    ".docx": "docx",
    ".csv": "csv",
    ".xlsx": "xlsx",
    ".json": "json",
    ".jsonl": "jsonl",
    ".html": "html",
    ".htm": "html",
    ".md": "markdown",
    ".markdown": "markdown",
}

TEXT_FORMATS = frozenset({"txt", "csv", "json", "jsonl", "html", "markdown"})

CANONICAL_MIME: dict[str, str] = {
    "txt": "text/plain",
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "csv": "text/csv",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "json": "application/json",
    "jsonl": "application/jsonl",
    "html": "text/html",
    "markdown": "text/markdown",
}

# Client-declared MIME types are advisory (browsers/OSes disagree wildly);
# content sniffing is the real gate. These sets only catch obvious mismatches.
GENERIC_MIME = frozenset({"", "application/octet-stream", "binary/octet-stream"})

ACCEPTED_DECLARED_MIME: dict[str, frozenset[str]] = {
    "txt": frozenset({"text/plain"}),
    "pdf": frozenset({"application/pdf", "application/x-pdf"}),
    "docx": frozenset({CANONICAL_MIME["docx"], "application/zip", "application/x-zip-compressed"}),
    "csv": frozenset({
        "text/csv", "application/csv", "text/x-csv", "text/comma-separated-values",
        "application/vnd.ms-excel", "text/plain",
    }),
    "xlsx": frozenset({CANONICAL_MIME["xlsx"], "application/zip", "application/x-zip-compressed"}),
    "json": frozenset({"application/json", "text/json", "text/plain"}),
    "jsonl": frozenset({
        "application/jsonl", "application/x-jsonlines", "application/jsonlines",
        "application/x-ndjson", "application/ndjson", "application/json", "text/plain",
    }),
    "html": frozenset({"text/html", "application/xhtml+xml"}),
    "markdown": frozenset({"text/markdown", "text/x-markdown", "text/plain"}),
}
