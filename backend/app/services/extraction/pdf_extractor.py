"""PDF extraction with PyMuPDF.

* Page-by-page, with page offsets recorded in metadata (page references).
* Tables are detected and emitted as markdown in reading position; the text
  blocks they cover are suppressed so table text is not duplicated.
* Scanned pages (image-only, little text) are reported, and OCR'd with
  Tesseract when OCR is enabled.
* The document outline (TOC) is kept as heading metadata.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pymupdf

from app.core.exceptions import ExtractionError
from app.services.extraction.base import BaseExtractor, ExtractedUnit

_META_KEYS = {
    "title": "title",
    "author": "author",
    "subject": "subject",
    "keywords": "keywords",
    "creator": "creator",
    "producer": "producer",
    "creationDate": "creation_date",
}


def _page_ranges(pages: list[int]) -> str:
    if not pages:
        return ""
    ranges: list[str] = []
    start = prev = pages[0]
    for p in pages[1:]:
        if p == prev + 1:
            prev = p
            continue
        ranges.append(f"{start}-{prev}" if start != prev else str(start))
        start = prev = p
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return ", ".join(ranges)


def _overlap_ratio(block: pymupdf.Rect, table: pymupdf.Rect) -> float:
    area = block.get_area()
    if area <= 0:
        return 0.0
    inter = pymupdf.Rect(block).intersect(table)
    return 0.0 if inter.is_empty else inter.get_area() / area


class PdfExtractor(BaseExtractor):
    name = "pymupdf"
    version = "1.0.0"
    formats = ("pdf",)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._ocr_failed = False

    def extract(self, path: Path) -> Iterator[ExtractedUnit]:
        try:
            doc = pymupdf.open(path)
        except Exception as exc:
            raise ExtractionError(
                f"Could not open PDF; the file appears to be corrupted ({exc})."
            ) from exc

        with doc:
            if doc.needs_pass:
                raise ExtractionError("PDF is password-protected. Remove the password and re-upload.")
            if doc.page_count == 0:
                raise ExtractionError("PDF contains no pages.")

            base_meta: dict[str, Any] = {"page_count": doc.page_count}
            for src, dst in _META_KEYS.items():
                value = (doc.metadata or {}).get(src)
                if value:
                    base_meta[dst] = value
            try:
                outline = [
                    {"level": lvl, "title": title, "page": page}
                    for lvl, title, page, *_ in doc.get_toc(simple=True)[:500]
                ]
            except Exception:  # malformed outlines are common; not fatal
                outline = []

            max_chars = self.options.max_document_chars
            parts: list[str] = []
            pages: list[dict[str, int]] = []
            length = 0
            part_index = 0
            scanned: list[int] = []
            ocr_pages: list[int] = []

            for page in doc:
                page_no = page.number + 1
                try:
                    text, info = self._page_text(page)
                except Exception as exc:
                    self.warn(f"Page {page_no}: text extraction failed ({exc}); page skipped.")
                    continue
                if info.get("scanned"):
                    scanned.append(page_no)
                if info.get("ocr"):
                    ocr_pages.append(page_no)
                text = text.strip()
                if not text:
                    continue
                if parts and length + 2 + len(text) > max_chars:
                    yield self._unit(parts, pages, base_meta, outline, part_index)
                    parts, pages, length = [], [], 0
                    part_index += 1
                start = length + 2 if parts else 0
                parts.append(text)
                length = start + len(text)
                pages.append({"page": page_no, "start": start, "end": length})

            if parts:
                yield self._unit(
                    parts, pages, base_meta, outline, part_index,
                    extra={"ocr_pages": ocr_pages, "scanned_pages": scanned},
                )

            if scanned:
                self.warn(
                    f"{len(scanned)} page(s) look like scanned images with no text layer "
                    f"(pages {_page_ranges(scanned)}). Enable OCR to extract them."
                )
            if ocr_pages:
                self.warn(f"OCR was applied to {len(ocr_pages)} page(s): {_page_ranges(ocr_pages)}.")

    def _unit(
        self,
        parts: list[str],
        pages: list[dict[str, int]],
        base_meta: dict[str, Any],
        outline: list[dict[str, Any]],
        part_index: int,
        extra: dict[str, Any] | None = None,
    ) -> ExtractedUnit:
        meta: dict[str, Any] = {
            **base_meta,
            "page_start": pages[0]["page"],
            "page_end": pages[-1]["page"],
            "pages": pages,
            "part": part_index,
        }
        if outline:
            meta["outline"] = [o for o in outline if pages[0]["page"] <= o["page"] <= pages[-1]["page"]]
        if extra:
            meta.update({k: v for k, v in extra.items() if v})
        return ExtractedUnit(
            content="\n\n".join(parts), metadata=meta, title=base_meta.get("title")
        )

    def _page_text(self, page: pymupdf.Page) -> tuple[str, dict[str, bool]]:
        info: dict[str, bool] = {}
        text = self._layout_text(page)
        if len(text.strip()) < self.options.ocr_min_chars_per_page and page.get_images(full=False):
            if self.options.enable_ocr and not self._ocr_failed:
                try:
                    textpage = page.get_textpage_ocr(
                        language=self.options.ocr_language, dpi=300, full=True
                    )
                    ocr_text = page.get_text("text", textpage=textpage, sort=True)
                    if len(ocr_text.strip()) > len(text.strip()):
                        text = ocr_text
                        info["ocr"] = True
                except Exception as exc:
                    self._ocr_failed = True
                    self.warn(
                        f"OCR failed; is Tesseract installed and on PATH? ({exc}). "
                        "Remaining scanned pages were skipped."
                    )
                    info["scanned"] = True
            else:
                info["scanned"] = True
        return text, info

    def _layout_text(self, page: pymupdf.Page) -> str:
        tables: list[tuple[pymupdf.Rect, str]] = []
        if self.options.extract_tables:
            try:
                for table in page.find_tables().tables:
                    if table.row_count < 2:
                        continue
                    markdown = table.to_markdown(clean=False).strip()
                    if markdown:
                        tables.append((pymupdf.Rect(table.bbox), markdown))
            except Exception as exc:
                self.warn(f"Table detection failed on page {page.number + 1} ({exc}).")

        out: list[str] = []
        emitted: set[int] = set()
        # Native block order follows the content stream, which keeps
        # multi-column layouts in reading order better than y-sorting.
        for block in page.get_text("blocks"):
            if block[6] != 0:  # image block
                continue
            rect = pymupdf.Rect(block[:4])
            hit = next(
                (i for i, (trect, _) in enumerate(tables) if _overlap_ratio(rect, trect) > 0.5),
                None,
            )
            if hit is not None:
                if hit not in emitted:
                    out.append(tables[hit][1])
                    emitted.add(hit)
                continue
            text = block[4].strip()
            if text:
                out.append(text)
        out.extend(md for i, (_, md) in enumerate(tables) if i not in emitted)
        return "\n\n".join(out)
