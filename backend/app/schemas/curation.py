"""Curation configuration (Phase 2: clean -> deduplicate -> filter).

Like extraction, the full resolved configuration is stored on every curation
job with a hash, so a run can be reproduced exactly."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

LANG_CODE = re.compile(r"^[a-z]{2,3}(-[A-Za-z]{2,4})?$")


class CleaningOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fix_unicode: bool = Field(default=True, description="Repair mojibake and broken Unicode (ftfy), NFC-normalise.")
    remove_control_chars: bool = Field(default=True, description="Drop non-printing control characters.")
    normalize_whitespace: bool = Field(
        default=True, description="Trim trailing spaces, collapse runs of spaces and of blank lines."
    )
    remove_boilerplate: bool = Field(
        default=True,
        description="Drop short navigation, cookie and footer lines (built-in rules). "
        "Code blocks and markdown tables are never touched.",
    )
    custom_patterns: list[str] = Field(
        default_factory=list, max_length=50,
        description="Extra regular expressions; a line that fully matches one is removed (case-insensitive).",
    )

    @field_validator("custom_patterns")
    @classmethod
    def _valid_patterns(cls, patterns: list[str]) -> list[str]:
        cleaned = []
        for pattern in patterns:
            pattern = pattern.strip()
            if not pattern:
                continue
            if len(pattern) > 300:
                raise ValueError("Each custom pattern must be at most 300 characters.")
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"Invalid regular expression {pattern!r}: {exc}") from exc
            cleaned.append(pattern)
        return cleaned


class DedupOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    exact: bool = Field(default=True, description="Remove exact duplicates (case, spacing and punctuation ignored).")
    fuzzy: bool = Field(default=True, description="Remove near-duplicates with MinHash/LSH (needs IBM DPK).")
    fuzzy_threshold: float = Field(
        default=0.8, ge=0.5, le=0.99, description="Jaccard similarity above which two documents are near-duplicates."
    )
    word_shingle_size: int = Field(default=5, ge=1, le=20)


class FilterOptions(BaseModel):
    """Each rule is a keep-condition; None disables it. Rules marked DPK need
    IBM Data Prep Kit's quality annotators and are skipped (and recorded as
    skipped) when curation runs on the native engine."""

    model_config = ConfigDict(extra="forbid")

    max_replacement_char_ratio: float | None = Field(
        default=0.01, ge=0, le=1,
        description="Share of U+FFFD replacement characters: a sign of extraction or encoding damage.",
    )
    min_words: int | None = Field(default=5, ge=1, le=1_000_000)
    max_words: int | None = Field(default=None, ge=1, le=100_000_000)
    max_symbol_to_word_ratio: float | None = Field(
        default=0.1, ge=0, le=10, description="Hash (#) and ellipsis symbols per word (Gopher: 0.1). DPK."
    )
    max_ellipsis_line_ratio: float | None = Field(
        default=0.3, ge=0, le=1, description="Fraction of lines ending in an ellipsis (Gopher: 0.3). DPK."
    )
    max_bullet_point_ratio: float | None = Field(
        default=None, ge=0, le=1, description="Fraction of lines starting with a bullet (Gopher: 0.9). DPK."
    )
    min_alphabet_word_ratio: float | None = Field(
        default=None, ge=0, le=1, description="Fraction of words containing a letter (Gopher: 0.8). DPK."
    )
    max_duplicate_line_fraction: float | None = Field(
        default=0.3, ge=0, le=1, description="Fraction of lines that repeat (Gopher: 0.3). DPK."
    )
    max_duplicate_ngram_fraction: float | None = Field(
        default=None, ge=0, le=1, description="Characters inside repeated 5-grams (Gopher: 0.15). DPK."
    )
    reject_lorem_ipsum: bool = Field(default=True, description="Placeholder text. DPK.")
    reject_bad_words: bool = Field(
        default=False, description="LDNOOBW word list. Off by default: it flags legitimate technical text. DPK."
    )
    languages: list[str] = Field(
        default_factory=list, max_length=50, description="Keep only these ISO 639 codes (empty = any language)."
    )
    min_language_score: float | None = Field(default=None, ge=0, le=1)
    quality_language: Literal["en", "ja", "de", "es", "fr"] = Field(
        default="en", description="Language profile for the DPK quality statistics."
    )

    @field_validator("languages")
    @classmethod
    def _valid_languages(cls, codes: list[str]) -> list[str]:
        out = []
        for code in codes:
            code = code.strip()
            if not code:
                continue
            if not LANG_CODE.match(code):
                raise ValueError(f"Invalid language code {code!r} (expected e.g. 'en' or 'pt-BR').")
            if code not in out:
                out.append(code)
        return out


class CurationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    engine: Literal["auto", "dpk", "native"] = Field(
        default="auto",
        description="auto = IBM Data Prep Kit when installed, else the native engine. Resolved when the job is created.",
    )
    cleaning: CleaningOptions = Field(default_factory=CleaningOptions)
    dedup: DedupOptions = Field(default_factory=DedupOptions)
    filtering: FilterOptions = Field(default_factory=FilterOptions)
