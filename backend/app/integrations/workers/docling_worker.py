"""Docling conversion worker. Runs inside the isolated `docling` environment:

    <engines>/docling/.venv/Scripts/python.exe -I docling_worker.py request.json

Standalone on purpose (no `app` imports): it must work with only Docling
installed. Protocol: JSON request file in; one JSON event per line on stdout;
logs on stderr. Output per file is JSONL of neutral units
{"content", "metadata", "title"}, so no Docling types leak into CorpusForge.

PDF units are built page by page (Docling markdown per page) so each unit keeps
page references; long documents are split at page boundaries, never truncated.
Docling's layout model labels page headers/footers as furniture, which the
markdown export leaves out."""

from __future__ import annotations

import json
import logging
import sys
import time
import traceback
from pathlib import Path
from typing import Any


def emit(event: str, **payload: Any) -> None:
    sys.stdout.write(json.dumps({"event": event, **payload}, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def build_converter(options: dict[str, Any]) -> Any:
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        EasyOcrOptions,
        OcrMode,
        PdfPipelineOptions,
        RapidOcrOptions,
        TableFormerMode,
        TesseractOcrOptions,
    )
    from docling.document_converter import DocumentConverter, PdfFormatOption

    pipeline = PdfPipelineOptions()
    pipeline.do_ocr = bool(options.get("do_ocr"))
    if pipeline.do_ocr:
        engine = options.get("ocr_engine", "rapidocr")
        # Docling >=2.15x: OCR scope is `mode` (FULL_PAGE replaces force_full_page_ocr).
        mode = OcrMode.FULL_PAGE if options.get("force_full_page_ocr") else OcrMode.DEFAULT
        if engine == "easyocr":
            pipeline.ocr_options = EasyOcrOptions(mode=mode, use_gpu=False)
        elif engine == "tesseract":
            langs = options.get("ocr_languages") or ["eng"]
            pipeline.ocr_options = TesseractOcrOptions(lang=langs, mode=mode)
        else:
            pipeline.ocr_options = RapidOcrOptions(mode=mode)
    pipeline.do_table_structure = bool(options.get("do_table_structure", True))
    if pipeline.do_table_structure:
        pipeline.table_structure_options.mode = (
            TableFormerMode.FAST if options.get("table_mode") == "fast" else TableFormerMode.ACCURATE
        )
        pipeline.table_structure_options.do_cell_matching = True
    if options.get("document_timeout"):
        pipeline.document_timeout = float(options["document_timeout"])
    device = {"cpu": AcceleratorDevice.CPU, "mps": AcceleratorDevice.MPS,
              "cuda": AcceleratorDevice.CUDA}.get(str(options.get("device", "auto")), AcceleratorDevice.AUTO)
    pipeline.accelerator_options = AcceleratorOptions(num_threads=int(options.get("num_threads", 4)), device=device)
    return DocumentConverter(
        allowed_formats=[InputFormat.PDF, InputFormat.DOCX],
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline)},
    )


def _label(item: Any) -> str:
    label = getattr(item, "label", "")
    return str(getattr(label, "value", label))


def outline_of(document: Any) -> list[dict[str, Any]]:
    """Headings with level and page (the document hierarchy)."""
    outline: list[dict[str, Any]] = []
    for item, _depth in document.iterate_items():
        label = _label(item)
        if label not in ("title", "section_header"):
            continue
        text = (getattr(item, "text", "") or "").strip()
        if not text:
            continue
        prov = getattr(item, "prov", None) or []
        outline.append({
            "level": 1 if label == "title" else int(getattr(item, "level", 1) or 1) + 1,
            "title": text,
            "page": prov[0].page_no if prov else None,
        })
        if len(outline) >= 500:
            break
    return outline


def units_for(document: Any, fmt: str, max_chars: int, base_meta: dict[str, Any]) -> list[dict[str, Any]]:
    outline = outline_of(document)
    # Prefer an explicit title; otherwise the first (highest-level) heading.
    title = next((o["title"] for o in outline if o["level"] == 1), None)
    if title is None and outline:
        title = min(outline, key=lambda o: o["level"])["title"]
    page_numbers = sorted(document.pages.keys()) if getattr(document, "pages", None) else []

    if fmt != "pdf" or not page_numbers:
        content = document.export_to_markdown()
        meta = {**base_meta, "headings": [{"level": o["level"], "text": o["title"]} for o in outline]}
        return [{"content": content, "metadata": meta, "title": title}]

    units: list[dict[str, Any]] = []
    parts: list[str] = []
    pages: list[dict[str, int]] = []
    length = 0

    def flush() -> None:
        first, last = pages[0]["page"], pages[-1]["page"]
        units.append({
            "content": "\n\n".join(parts),
            "metadata": {
                **base_meta,
                "page_start": first,
                "page_end": last,
                "pages": list(pages),
                "part": len(units),
                "outline": [o for o in outline if o["page"] is not None and first <= o["page"] <= last],
            },
            "title": title,
        })

    for page_no in page_numbers:
        text = document.export_to_markdown(page_no=page_no).strip()
        if not text:
            continue
        if parts and length + 2 + len(text) > max_chars:
            flush()
            parts, pages, length = [], [], 0
        start = length + 2 if parts else 0
        parts.append(text)
        length = start + len(text)
        pages.append({"page": page_no, "start": start, "end": length})
    if parts:
        flush()
    return units


def convert_file(converter: Any, spec: dict[str, Any], options: dict[str, Any]) -> dict[str, Any]:
    from docling.datamodel.base_models import ConversionStatus

    started = time.monotonic()
    result = converter.convert(spec["input_path"], raises_on_error=False)
    warnings: list[str] = []
    status = str(getattr(result.status, "value", result.status))
    errors = [getattr(e, "error_message", str(e)) for e in (getattr(result, "errors", None) or [])]
    if result.status == ConversionStatus.FAILURE or result.document is None:
        return {"ok": False, "status": status,
                "error": "Docling could not convert this file" + (f": {'; '.join(errors[:3])}" if errors else "."),
                "seconds": round(time.monotonic() - started, 2)}
    if result.status == ConversionStatus.PARTIAL_SUCCESS:
        warnings.append("Docling converted the document only partially" +
                        (f": {'; '.join(errors[:3])}" if errors else "."))

    document = result.document
    page_count = len(document.pages) if getattr(document, "pages", None) else None
    tables = len(getattr(document, "tables", []) or [])
    pictures = len(getattr(document, "pictures", []) or [])
    base_meta: dict[str, Any] = {
        "engine": "docling",
        "table_count": tables,
        "picture_count": pictures,
        "ocr_enabled": bool(options.get("do_ocr")),
    }
    if page_count:
        base_meta["page_count"] = page_count
    if pictures and not options.get("do_ocr"):
        warnings.append(f"{pictures} picture(s) found; text inside images is only extracted with OCR enabled.")

    units = units_for(document, spec["format"], int(options.get("max_document_chars", 1_000_000)), base_meta)
    output = Path(spec["output_path"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as fh:
        for unit in units:
            fh.write(json.dumps(unit, ensure_ascii=False) + "\n")
    return {"ok": True, "status": status, "output_path": str(output), "units": len(units),
            "page_count": page_count, "warnings": warnings,
            "seconds": round(time.monotonic() - started, 2)}


def main() -> int:
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
    request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    options = request.get("options", {})
    import docling

    version = getattr(docling, "__version__", None)
    if version is None:
        from importlib.metadata import version as pkg_version

        version = pkg_version("docling")
    emit("loading", docling_version=version)
    try:
        converter = build_converter(options)
    except Exception as exc:
        emit("fatal", error=f"Could not configure Docling: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        return 2

    for spec in request["files"]:
        emit("file_start", file_id=spec["file_id"])
        try:
            outcome = convert_file(converter, spec, options)
        except Exception as exc:  # keep going with the other files
            traceback.print_exc()
            outcome = {"ok": False, "error": f"Docling error: {type(exc).__name__}: {exc}"}
        emit("file_done", file_id=spec["file_id"], **outcome)
    emit("finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
