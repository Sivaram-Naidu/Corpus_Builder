"""Text normalisation and configurable line-level cleaning.

IBM Data Prep Kit has no general cleaning transform, so this stays custom
(ftfy + rules). It is deliberately conservative: it must not remove meaningful
technical content.

* Fenced code blocks are never modified (not even whitespace).
* Markdown tables and headings are never removed by the built-in rules.
* A line is only removed as navigation when it looks like a menu: three or
  more short, capitalised items separated by | • · ». Shell pipelines
  (`cat x | grep y | wc -l`) do not match.
* Boilerplate phrases must make up the *whole* line (e.g. "Cookie Policy"),
  never part of a sentence.

Every removal is counted per rule and a few samples are kept for the audit
trail shown in the UI."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache

import ftfy

from app.schemas.curation import CleaningOptions

_FENCE = re.compile(r"^\s*(```|~~~)")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u200b\u200c\u200d\u2060\ufeff]")
_SPACE_RUN = re.compile(r"(?<=\S)[ \t\u00a0\u2000-\u200a\u202f\u205f\u3000]{2,}")
_NBSP = re.compile(r"[\u00a0\u2000-\u200a\u202f\u205f]")
_NAV_SEPARATORS = re.compile(r"\s+[|•·»]\s+|\s*[•·»]\s*")
_NAV_ITEM = re.compile(r"^[A-Z0-9][\w&'’.,:+ -]*$")
_NAV_ITEM_EXCLUDE = re.compile(r"[=$/\\(){}\[\]<>;`\"]|\s-{1,2}\w")
_PAGE_NUMBER = re.compile(r"^(page|pg\.?)\s*\d+(\s*(of|/)\s*\d+)?$", re.IGNORECASE)

_PREFIX = r"(?:(?:footer|header|nav(?:igation)?)\s*:\s*)?"
_BOILERPLATE_PHRASES = (
    r"cookie (?:policy|settings|preferences|notice)",
    r"(?:accept|reject|manage) (?:all )?cookies",
    r"we use cookies\b.{0,100}",
    r"privacy(?: policy| notice| statement)?",
    r"terms(?: of (?:use|service))?",
    r"terms (?:and|&) conditions",
    r"(?:©|\(c\)|copyright)\s*.{0,80}?all rights reserved",
    r"all rights reserved",
    r"skip to (?:main )?content",
    r"back to top",
    r"share (?:this|on) (?:article|page|post|facebook|twitter|linkedin|x)",
    r"(?:subscribe|sign up) (?:to|for) (?:our|the) newsletter",
    r"follow us(?: on .{1,40})?",
    r"print (?:this )?page",
    r"(?:was this (?:page|article) helpful\??)",
)
_BOILERPLATE = re.compile(
    rf"^{_PREFIX}(?:{'|'.join(_BOILERPLATE_PHRASES)})[.!:]?$", re.IGNORECASE
)
_BOILERPLATE_MAX_LEN = 140
_CUSTOM_MAX_LINE = 2000
_SAMPLES = 5

_FTFY_CONFIG = ftfy.TextFixerConfig(uncurl_quotes=False, explain=False, normalization="NFC")


@dataclass
class CleanResult:
    text: str
    chars_before: int
    lines_removed: int = 0
    removed_by_rule: Counter[str] = field(default_factory=Counter)
    removed_samples: list[str] = field(default_factory=list)
    replacement_chars: int = 0  # U+FFFD left after fixing: a sign of extraction damage

    @property
    def chars_after(self) -> int:
        return len(self.text)


@lru_cache(maxsize=64)
def _compile_custom(patterns: tuple[str, ...]) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(p, re.IGNORECASE) for p in patterns)


def _is_table_line(stripped: str) -> bool:
    return stripped.startswith("|") or (stripped.endswith("|") and stripped.count("|") >= 2)


def _is_navigation(stripped: str) -> bool:
    if len(stripped) > _BOILERPLATE_MAX_LEN:
        return False
    items = [i.strip() for i in _NAV_SEPARATORS.split(stripped) if i.strip()]
    if len(items) < 3:
        return False
    for item in items:
        if len(item) > 30 or len(item.split()) > 4:
            return False
        if not _NAV_ITEM.match(item) or _NAV_ITEM_EXCLUDE.search(item):
            return False
        if item.endswith((".", "!", "?")):  # a sentence, not a menu label
            return False
    return True


def builtin_rule(stripped: str) -> str | None:
    """Name of the built-in rule that removes this (stripped, non-code,
    non-table, non-heading) line, if any."""
    if not stripped or len(stripped) > _BOILERPLATE_MAX_LEN:
        return None
    if _PAGE_NUMBER.match(stripped):
        return "page_number"
    if _BOILERPLATE.match(stripped):
        return "boilerplate_phrase"
    if _is_navigation(stripped):
        return "navigation"
    return None


def clean_text(text: str, options: CleaningOptions) -> CleanResult:
    result = CleanResult(text=text, chars_before=len(text))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if options.fix_unicode:
        text = ftfy.fix_text(text, _FTFY_CONFIG)
    else:
        text = unicodedata.normalize("NFC", text)

    custom = _compile_custom(tuple(options.custom_patterns)) if options.custom_patterns else ()
    out: list[str] = []
    in_fence = False
    for line in text.split("\n"):
        if _FENCE.match(line):
            in_fence = not in_fence
            out.append(line)
            continue
        if in_fence:
            out.append(line)  # code is verbatim
            continue
        if options.remove_control_chars:
            line = _CONTROL.sub("", line)
        if options.normalize_whitespace:
            line = _NBSP.sub(" ", line)
            if not line.startswith(("    ", "\t")):  # keep alignment in indented code
                line = _SPACE_RUN.sub(" ", line)
            line = line.rstrip()
        stripped = line.strip()

        rule: str | None = None
        if custom and len(stripped) <= _CUSTOM_MAX_LINE and any(p.fullmatch(stripped) for p in custom):
            rule = "custom_pattern"
        elif options.remove_boilerplate and not _is_table_line(stripped) and not stripped.startswith("#"):
            rule = builtin_rule(stripped)
        if rule:
            result.lines_removed += 1
            result.removed_by_rule[rule] += 1
            if len(result.removed_samples) < _SAMPLES:
                result.removed_samples.append(stripped[:200])
            continue
        if options.normalize_whitespace and not stripped and out and not out[-1].strip():
            continue  # collapse runs of blank lines (outside code only)
        out.append(line)

    while out and not out[0].strip():
        out.pop(0)
    while out and not out[-1].strip():
        out.pop()
    text = "\n".join(out)
    result.text = text
    result.replacement_chars = text.count("\ufffd")
    return result
