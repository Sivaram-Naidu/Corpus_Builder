"""Filter rules: one catalogue that turns FilterOptions into keep-conditions.

Each rule has a stable id (stored on rejected documents), a human label, and
how it is evaluated:

* `sql`      - a DuckDB keep-condition for IBM DPK's filter transform, over the
               columns DPK's annotators add (docq_*, dup_*, lang, lang_score).
* `native`   - a Python keep-condition for the native engine, or None when
               the rule needs DPK's annotators (then it is skipped and the skip
               is recorded on the job).
* `cleaning` - evaluated by CorpusForge during cleaning, for every engine.

SQL is built only from validated numbers and language codes (see the schema),
never from free text."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from app.schemas.curation import FilterOptions


@dataclass(frozen=True)
class DocFacts:
    """What the native engine knows about a cleaned document."""

    words: int
    chars: int
    replacement_chars: int
    language: str | None
    language_score: float | None


@dataclass(frozen=True)
class Rule:
    id: str
    label: str
    sql: str | None = None
    native: Callable[[DocFacts], bool] | None = None
    cleaning: bool = False  # evaluated during cleaning (engine-independent)
    needs: tuple[str, ...] = ()  # DPK annotators the SQL needs

    def describe(self) -> dict[str, Any]:
        return {"id": self.id, "label": self.label, "sql": self.sql,
                "native": self.native is not None or self.cleaning, "cleaning": self.cleaning}


# Always-on rule applied after cleaning (not configurable).
EMPTY_RULE = Rule("empty_after_cleaning", "Empty after cleaning", cleaning=True)

RULE_LABELS: dict[str, str] = {EMPTY_RULE.id: EMPTY_RULE.label, "combined_filter": "Quality filter"}


def _num(value: float) -> str:
    return repr(float(value)) if isinstance(value, float) else str(int(value))


def build_rules(options: FilterOptions) -> list[Rule]:
    rules: list[Rule] = []

    def add(rule: Rule) -> None:
        rules.append(rule)
        RULE_LABELS[rule.id] = rule.label

    if options.max_replacement_char_ratio is not None:
        limit = options.max_replacement_char_ratio
        add(Rule("extraction_damage", f"Replacement characters (U+FFFD) above {limit:.0%} of text",
                 native=lambda f: f.chars == 0 or f.replacement_chars / f.chars <= limit, cleaning=True))
    if options.min_words is not None:
        n = options.min_words
        add(Rule("min_words", f"Fewer than {n} words", sql=f"docq_total_words >= {n}",
                 native=lambda f: f.words >= n, needs=("doc_quality",)))
    if options.max_words is not None:
        n = options.max_words
        add(Rule("max_words", f"More than {n} words", sql=f"docq_total_words <= {n}",
                 native=lambda f: f.words <= n, needs=("doc_quality",)))
    if options.max_symbol_to_word_ratio is not None:
        add(Rule("symbol_ratio", f"Symbol-to-word ratio above {options.max_symbol_to_word_ratio}",
                 sql=f"docq_symbol_to_word_ratio <= {_num(options.max_symbol_to_word_ratio)}",
                 needs=("doc_quality",)))
    if options.max_ellipsis_line_ratio is not None:
        add(Rule("ellipsis_lines", f"Lines ending in an ellipsis above {options.max_ellipsis_line_ratio:.0%}",
                 sql=f"docq_ellipsis_line_ratio <= {_num(options.max_ellipsis_line_ratio)}",
                 needs=("doc_quality",)))
    if options.max_bullet_point_ratio is not None:
        add(Rule("bullet_lines", f"Bullet-point lines above {options.max_bullet_point_ratio:.0%}",
                 sql=f"docq_bullet_point_ratio <= {_num(options.max_bullet_point_ratio)}",
                 needs=("doc_quality",)))
    if options.min_alphabet_word_ratio is not None:
        add(Rule("alphabetic_words", f"Words with letters below {options.min_alphabet_word_ratio:.0%}",
                 sql=f"docq_alphabet_word_ratio >= {_num(options.min_alphabet_word_ratio)}",
                 needs=("doc_quality",)))
    if options.max_duplicate_line_fraction is not None:
        add(Rule("repeated_lines", f"Repeated lines above {options.max_duplicate_line_fraction:.0%}",
                 sql=f"dup_line_frac <= {_num(options.max_duplicate_line_fraction)}",
                 needs=("repetition",)))
    if options.max_duplicate_ngram_fraction is not None:
        add(Rule("repeated_ngrams", f"Text in repeated 5-grams above {options.max_duplicate_ngram_fraction:.0%}",
                 sql=f"dup_5_grams <= {_num(options.max_duplicate_ngram_fraction)}",
                 needs=("repetition",)))
    if options.reject_lorem_ipsum:
        add(Rule("lorem_ipsum", "Contains placeholder text (lorem ipsum)",
                 sql="docq_lorem_ipsum_ratio = 0", needs=("doc_quality",)))
    if options.reject_bad_words:
        add(Rule("bad_words", "Contains words from the LDNOOBW list",
                 sql="docq_contain_bad_word = false", needs=("doc_quality",)))
    if options.languages:
        codes = list(options.languages)
        quoted = ", ".join(f"'{c}'" for c in codes)
        add(Rule("language", f"Language not in {', '.join(codes)} (or not detectable)", sql=f"lang IN ({quoted})",
                 native=lambda f: f.language in codes, needs=("lang_id",)))
    if options.min_language_score is not None:
        score = options.min_language_score
        add(Rule("language_confidence", f"Language confidence below {score}",
                 sql=f"lang_score >= {_num(score)}",
                 native=lambda f: f.language_score is not None and f.language_score >= score,
                 needs=("lang_id",)))
    return rules


def label_for(rule_id: str) -> str:
    return RULE_LABELS.get(rule_id, rule_id.replace("_", " ").capitalize())
