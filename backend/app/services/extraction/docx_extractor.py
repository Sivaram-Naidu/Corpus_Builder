"""DOCX extraction with python-docx, walking the body in document order so that
headings, lists, tables and code blocks keep their position and structure."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from docx import Document as load_docx
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.core.exceptions import ExtractionError
from app.services.extraction.base import BaseExtractor, ExtractedUnit
from app.utils.text import render_markdown_table

MONOSPACE_FONTS = {
    "consolas", "courier new", "courier", "lucida console", "menlo", "monaco",
    "source code pro", "fira code", "cascadia code", "cascadia mono",
    "dejavu sans mono", "jetbrains mono", "roboto mono",
}
_HEADING_RE = re.compile(r"heading\s*(\d)")


class DocxExtractor(BaseExtractor):
    name = "python-docx"
    version = "1.0.0"
    formats = ("docx",)

    def extract(self, path: Path) -> Iterator[ExtractedUnit]:
        try:
            document = load_docx(str(path))
        except Exception as exc:
            raise ExtractionError(
                f"Could not open DOCX; the file appears to be corrupted ({type(exc).__name__}: {exc})."
            ) from exc

        blocks: list[str] = []
        code_lines: list[str] = []
        headings: list[dict[str, Any]] = []
        paragraph_count = 0
        table_count = 0

        def flush_code() -> None:
            if code_lines:
                blocks.append("```\n" + "\n".join(code_lines).strip("\n") + "\n```")
                code_lines.clear()

        for child in document.element.body.iterchildren():
            if child.tag == qn("w:p"):
                paragraph = Paragraph(child, document)
                text = paragraph.text
                if self._is_code(paragraph):
                    code_lines.append(text)
                    continue
                flush_code()
                if not text.strip():
                    continue
                paragraph_count += 1
                blocks.append(self._format_paragraph(paragraph, text.strip(), headings))
            elif child.tag == qn("w:tbl"):
                flush_code()
                try:
                    markdown = self._table_markdown(Table(child, document))
                except Exception as exc:
                    self.warn(f"Skipped a malformed table ({exc}).")
                    continue
                if markdown:
                    blocks.append(markdown)
                    table_count += 1
        flush_code()

        meta: dict[str, Any] = {
            "paragraph_count": paragraph_count,
            "table_count": table_count,
            "headings": headings[:500],
        }
        props = document.core_properties
        for key in ("title", "author", "subject", "keywords", "category"):
            value = getattr(props, key, None)
            if value:
                meta[key] = value
        for key in ("created", "modified"):
            value = getattr(props, key, None)
            if value:
                meta[key] = value.isoformat()

        title = props.title or (headings[0]["text"] if headings else None)
        yield ExtractedUnit(content="\n\n".join(blocks), metadata=meta, title=title)

    @staticmethod
    def _style_name(paragraph: Paragraph) -> str:
        try:
            return (paragraph.style.name or "").lower() if paragraph.style is not None else ""
        except Exception:
            return ""

    def _is_code(self, paragraph: Paragraph) -> bool:
        style = self._style_name(paragraph)
        if any(token in style for token in ("code", "preformatted", "source")):
            return True
        runs = [r for r in paragraph.runs if r.text.strip()]
        if not runs:
            return False
        return all((r.font.name or "").lower() in MONOSPACE_FONTS for r in runs)

    def _format_paragraph(
        self, paragraph: Paragraph, text: str, headings: list[dict[str, Any]]
    ) -> str:
        style = self._style_name(paragraph)
        if style == "title":
            headings.append({"level": 1, "text": text})
            return f"# {text}"
        if match := _HEADING_RE.match(style):
            level = min(max(int(match.group(1)), 1), 6)
            headings.append({"level": level, "text": text})
            return f"{'#' * level} {text}"

        p_pr = paragraph._p.pPr
        num_pr = p_pr.numPr if p_pr is not None else None
        if "list" in style or num_pr is not None:
            level = 0
            if num_pr is not None and num_pr.ilvl is not None and num_pr.ilvl.val is not None:
                level = int(num_pr.ilvl.val)
            marker = "1." if "number" in style else "-"
            return f"{'  ' * level}{marker} {text}"
        if "quote" in style:
            return f"> {text}"
        return text

    @staticmethod
    def _table_markdown(table: Table) -> str:
        rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
        rows = [r for r in rows if any(r)]
        if not rows:
            return ""
        if len(rows) == 1:
            return " | ".join(rows[0])
        return render_markdown_table(rows[0], rows[1:])
