"""Text helpers shared by extractors: encoding detection, language detection,
markdown table rendering and structure-aware splitting."""

from __future__ import annotations

import re
import threading
from collections.abc import Iterator, Sequence

from charset_normalizer import from_bytes
from langdetect import DetectorFactory, LangDetectException, detect_langs

DetectorFactory.seed = 0  # deterministic language detection
_LANG_LOCK = threading.Lock()

_BOMS: tuple[tuple[bytes, str], ...] = (
    (b"\xef\xbb\xbf", "utf-8-sig"),
    (b"\xff\xfe\x00\x00", "utf-32"),
    (b"\x00\x00\xfe\xff", "utf-32"),
    (b"\xff\xfe", "utf-16"),
    (b"\xfe\xff", "utf-16"),
)


def bom_encoding(sample: bytes) -> str | None:
    for bom, encoding in _BOMS:
        if sample.startswith(bom):
            return encoding
    return None


def detect_encoding(sample: bytes) -> str:
    """Best-effort encoding detection from a leading sample of a file."""
    if (enc := bom_encoding(sample)) is not None:
        return enc
    try:
        sample.decode("utf-8")
        return "utf-8"
    except UnicodeDecodeError as exc:
        # The sample may cut a multi-byte character in half at its end.
        if exc.start >= len(sample) - 3:
            try:
                sample[: exc.start].decode("utf-8")
                return "utf-8"
            except UnicodeDecodeError:
                pass
    best = from_bytes(sample).best()
    if best is not None and best.encoding:
        return best.encoding
    return "cp1252"


def detect_language(text: str, sample_chars: int = 4000) -> tuple[str | None, float | None]:
    sample = text[:sample_chars]
    if sum(ch.isalpha() for ch in sample) < 20:
        return None, None
    try:
        with _LANG_LOCK:
            candidates = detect_langs(sample)
    except LangDetectException:
        return None, None
    if not candidates:
        return None, None
    best = candidates[0]
    return best.lang, round(float(best.prob), 3)


def word_count(text: str) -> int:
    return len(text.split())


def make_preview(text: str, limit: int = 400) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[:limit].rstrip() + "…"


def _md_cell(value: object) -> str:
    text = "" if value is None else str(value)
    text = re.sub(r"\s*\n\s*", " ", text).strip()
    return text.replace("|", "\\|")


def render_markdown_table(header: Sequence[object], rows: Sequence[Sequence[object]]) -> str:
    width = max([len(header), *(len(r) for r in rows)]) if (header or rows) else 0
    if width == 0:
        return ""
    head = [_md_cell(h) for h in header] + [""] * (width - len(header))
    if not any(head):
        head = [f"Column {i + 1}" for i in range(width)]
    lines = [
        "| " + " | ".join(head) + " |",
        "| " + " | ".join(["---"] * width) + " |",
    ]
    for row in rows:
        cells = [_md_cell(c) for c in row] + [""] * (width - len(row))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


_FENCE_RE = re.compile(r"^\s*(```|~~~)")


def split_long_text(text: str, max_chars: int) -> Iterator[str]:
    """Split text into parts of roughly max_chars at paragraph boundaries,
    never inside a fenced code block unless a part grows past 1.5x the limit.
    Nothing is dropped: joining the parts with blank lines restores the text."""
    if len(text) <= max_chars:
        yield text
        return
    hard_limit = int(max_chars * 1.5)
    buf: list[str] = []
    size = 0
    in_fence = False
    for para in text.split("\n\n"):
        for line in para.split("\n"):
            if _FENCE_RE.match(line):
                in_fence = not in_fence
        buf.append(para)
        size += len(para) + 2
        if size >= max_chars and (not in_fence or size >= hard_limit):
            yield "\n\n".join(buf)
            buf, size = [], 0
    if buf:
        yield "\n\n".join(buf)
