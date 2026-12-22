"""Engine selection: which extraction framework handles which format.

PDF and DOCX go to Docling when it is installed (or explicitly selected), with
PyMuPDF / python-docx as lightweight fallbacks. Simpler formats always use
native parsers: there is no benefit in routing them through a layout model."""

from __future__ import annotations

from app.core.exceptions import ExtractionError
from app.schemas.pipeline import ExtractionOptions
from app.services.extraction.base import BaseExtractor
from app.services.extraction.csv_extractor import CsvExtractor
from app.services.extraction.docx_extractor import DocxExtractor
from app.services.extraction.excel_extractor import ExcelExtractor
from app.services.extraction.html_extractor import HtmlExtractor
from app.services.extraction.json_extractor import JsonExtractor, JsonlExtractor
from app.services.extraction.pdf_extractor import PdfExtractor
from app.services.extraction.text_extractor import TextExtractor

DOCLING_FORMATS = ("pdf", "docx")

# Human-readable framework per native extractor (shown in the UI per stage).
FRAMEWORK_LABELS = {
    "docling": "Docling",
    "pymupdf": "PyMuPDF",
    "python-docx": "python-docx",
    "text": "Python text parser",
    "pandas-csv": "pandas",
    "openpyxl": "openpyxl",
    "json": "Python json",
    "jsonl": "Python json",
    "beautifulsoup": "BeautifulSoup",
}


def resolve_engines(options: ExtractionOptions, docling_available: bool) -> ExtractionOptions:
    """Replace 'auto' choices with concrete engines so the stored job config is
    reproducible. Raises if Docling is explicitly requested but unavailable."""
    updates: dict[str, str] = {}
    if options.pdf_engine == "auto":
        updates["pdf_engine"] = "docling" if docling_available else "pymupdf"
    if options.docx_engine == "auto":
        updates["docx_engine"] = "docling" if docling_available else "python-docx"
    resolved = options.model_copy(update=updates)
    if not docling_available and "docling" in (resolved.pdf_engine, resolved.docx_engine):
        raise ExtractionError(
            "Docling was selected as an extraction engine but is not installed. "
            "Run 'python scripts/setup_engine.py docling' or choose the PyMuPDF / python-docx engine."
        )
    return resolved


def uses_docling(fmt: str, options: ExtractionOptions) -> bool:
    return (fmt == "pdf" and options.pdf_engine == "docling") or (
        fmt == "docx" and options.docx_engine == "docling"
    )


def get_extractor(fmt: str, options: ExtractionOptions) -> BaseExtractor:
    """Native (in-process) extractors. Docling files are handled by the runner."""
    if uses_docling(fmt, options):
        raise ExtractionError(f"{fmt.upper()} is configured for Docling, which runs as a batch.")
    if fmt == "pdf":
        return PdfExtractor(options)
    if fmt in ("txt", "markdown"):
        return TextExtractor(options, fmt=fmt)
    simple: dict[str, type[BaseExtractor]] = {
        "docx": DocxExtractor,
        "csv": CsvExtractor,
        "xlsx": ExcelExtractor,
        "json": JsonExtractor,
        "jsonl": JsonlExtractor,
        "html": HtmlExtractor,
    }
    extractor_cls = simple.get(fmt)
    if extractor_cls is None:
        raise ExtractionError(f"No extractor available for format '{fmt}'.")
    return extractor_cls(options)
