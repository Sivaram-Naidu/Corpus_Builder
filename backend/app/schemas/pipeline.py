"""Processing configuration. The full config is stored on every job (with a
hash) so that any run can be reproduced exactly."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ExtractionOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pdf_engine: Literal["auto", "docling", "pymupdf"] = Field(
        default="auto",
        description="auto = Docling when installed, else PyMuPDF. Resolved when the job is created.",
    )
    docx_engine: Literal["auto", "docling", "python-docx"] = Field(
        default="auto",
        description="auto = Docling when installed, else python-docx. Resolved when the job is created.",
    )
    enable_ocr: bool = Field(default=False, description="OCR scanned/image pages.")
    ocr_engine: Literal["auto", "rapidocr", "easyocr", "tesseract"] = Field(
        default="auto",
        description="Docling OCR engine (auto = first available). PyMuPDF always uses Tesseract.",
    )
    docling_table_mode: Literal["accurate", "fast"] = "accurate"
    docling_document_timeout: float | None = Field(
        default=600, ge=10, le=86_400, description="Per-document Docling time limit in seconds."
    )
    ocr_language: str = Field(default="eng", pattern=r"^[A-Za-z_]{3,}(\+[A-Za-z_]{3,})*$")
    ocr_min_chars_per_page: int = Field(
        default=25, ge=0, le=10_000,
        description="Image pages with fewer text characters than this are treated as scanned.",
    )
    extract_tables: bool = True
    html_remove_boilerplate: bool = Field(
        default=True, description="Drop <nav>, <aside>, site headers/footers in HTML."
    )
    tabular_mode: Literal["auto", "rows", "table"] = Field(
        default="auto",
        description="rows: one document per row/record; table: markdown tables; "
        "auto: rows if a text column or instruction/answer columns exist, otherwise table.",
    )
    text_column: str | None = Field(default=None, max_length=200)
    json_text_field: str | None = Field(default=None, max_length=200)
    table_rows_per_document: int = Field(default=200, ge=1, le=100_000)
    max_document_chars: int = Field(
        default=1_000_000, ge=10_000, le=50_000_000,
        description="Longer documents are split at structural boundaries (never truncated).",
    )
    detect_language: bool = True


class ProcessRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file_ids: list[str] | None = Field(
        default=None, description="Specific files to process. Default: all pending/failed files."
    )
    reprocess: bool = Field(default=False, description="Re-extract files already extracted.")
    extraction: ExtractionOptions = Field(default_factory=ExtractionOptions)
