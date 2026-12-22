"""Plain text and Markdown extraction. Streams line by line, so arbitrarily
large files are split into parts at paragraph boundaries (outside code fences)
instead of being loaded whole. Raw line endings are preserved: normalisation is
the cleaning stage's job."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from app.schemas.pipeline import ExtractionOptions
from app.services.extraction.base import BaseExtractor, ExtractedUnit
from app.utils.text import detect_encoding

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
SAMPLE_BYTES = 64 * 1024


class TextExtractor(BaseExtractor):
    name = "text"
    version = "1.0.0"
    formats = ("txt", "markdown")

    def __init__(self, options: ExtractionOptions, fmt: str = "txt") -> None:
        super().__init__(options)
        self.fmt = fmt

    def extract(self, path: Path) -> Iterator[ExtractedUnit]:
        with open(path, "rb") as fh:
            encoding = detect_encoding(fh.read(SAMPLE_BYTES))

        is_markdown = self.fmt == "markdown"
        max_chars = self.options.max_document_chars
        hard_limit = int(max_chars * 1.5)

        buf: list[str] = []
        size = 0
        part = 0
        start_line = 1
        in_fence = False
        headings: list[dict[str, Any]] = []
        front_matter: str | None = None
        replaced = 0
        line_no = 0

        with open(path, encoding=encoding, errors="replace", newline="") as fh:
            lines = iter(fh)
            if is_markdown:
                front_matter, consumed, carry = self._read_front_matter(lines)
                line_no = consumed - len(carry)
                start_line = line_no + 1
                if carry:
                    lines = _prepend(carry, lines)

            for line in lines:
                line_no += 1
                replaced += line.count("\ufffd")
                if _FENCE_RE.match(line):
                    in_fence = not in_fence
                elif is_markdown and not in_fence and (m := _HEADING_RE.match(line.rstrip("\r\n"))):
                    if len(headings) < 500:
                        headings.append({"level": len(m.group(1)), "text": m.group(2), "line": line_no})
                buf.append(line)
                size += len(line)
                at_boundary = not line.strip() and not in_fence
                if size >= max_chars and (at_boundary or size >= hard_limit):
                    yield self._unit(buf, start_line, line_no, part, encoding, headings, front_matter)
                    part += 1
                    buf, size, start_line, headings = [], 0, line_no + 1, []

        if buf:
            yield self._unit(buf, start_line, line_no, part, encoding, headings, front_matter)
        if replaced:
            self.warn(
                f"{replaced} character(s) could not be decoded as {encoding} and were replaced with U+FFFD."
            )

    @staticmethod
    def _read_front_matter(lines: Iterator[str]) -> tuple[str | None, int, list[str]]:
        """Detect YAML front matter (--- ... ---) at the top of a markdown file.
        Returns (front_matter, lines_consumed, lines_to_reprocess)."""
        first = next(lines, None)
        if first is None:
            return None, 0, []
        if first.strip() != "---":
            return None, 1, [first]
        collected: list[str] = []
        consumed = 1
        for line in lines:
            consumed += 1
            if line.strip() in {"---", "..."}:
                return "".join(collected), consumed, []
            collected.append(line)
            if consumed > 200:
                break
        # Not real front matter: give everything back.
        return None, consumed, [first, *collected]

    def _unit(
        self,
        buf: list[str],
        start_line: int,
        end_line: int,
        part: int,
        encoding: str,
        headings: list[dict[str, Any]],
        front_matter: str | None,
    ) -> ExtractedUnit:
        meta: dict[str, Any] = {
            "encoding": encoding,
            "line_start": start_line,
            "line_end": end_line,
            "part": part,
        }
        if headings:
            meta["headings"] = headings
        if front_matter and part == 0:
            meta["front_matter"] = front_matter
        title = next((h["text"] for h in headings if h["level"] == 1), None)
        return ExtractedUnit(content="".join(buf), metadata=meta, title=title)


def _prepend(first: list[str], rest: Iterator[str]) -> Iterator[str]:
    yield from first
    yield from rest
