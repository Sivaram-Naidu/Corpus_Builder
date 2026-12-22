"""User-supplied regular expressions, run safely.

Patterns typed by users (custom cleaning rules) run against every line of a
corpus. Python's `re` has no timeout, so a pattern with catastrophic
backtracking such as ``(a|aa)+b`` could hang a job forever. These patterns are
therefore compiled with the `regex` package, whose match calls accept a
timeout, and are trial-run against a few hostile inputs when submitted.
"""

from __future__ import annotations

from functools import lru_cache

import regex

# Per-line limit while cleaning. Legitimate line patterns finish in microseconds.
MATCH_TIMEOUT_SECONDS = 0.1
_PROBE_TIMEOUT_SECONDS = 0.05
_PROBES = (
    "a" * 40 + "!",
    "aA1 " * 15 + "!",
    "-" * 60,
    " " * 60 + "x",
    "Home | About | Contact " * 4 + "!",
)
_FLAGS = regex.IGNORECASE | regex.V0


class SlowPatternError(Exception):
    """A user pattern exceeded its time limit."""

    def __init__(self, pattern: str) -> None:
        self.pattern = pattern
        self.message = (
            f"Custom pattern {pattern!r} took too long to match a line (catastrophic backtracking). "
            "Simplify it, for example by removing nested repetition such as (a+)+ or (a|aa)+."
        )
        super().__init__(self.message)


def validate_user_pattern(pattern: str) -> None:
    """Raise ValueError if `pattern` does not compile or is pathologically slow."""
    try:
        compiled = regex.compile(pattern, _FLAGS)
    except regex.error as exc:
        raise ValueError(f"Invalid regular expression {pattern!r}: {exc}") from exc
    for probe in _PROBES:
        try:
            compiled.fullmatch(probe, timeout=_PROBE_TIMEOUT_SECONDS)
        except TimeoutError as exc:
            raise ValueError(SlowPatternError(pattern).message) from exc


@lru_cache(maxsize=64)
def compile_user_patterns(patterns: tuple[str, ...]) -> tuple[regex.Pattern[str], ...]:
    return tuple(regex.compile(p, _FLAGS) for p in patterns)


def fullmatch_any(patterns: tuple[regex.Pattern[str], ...], text: str) -> bool:
    """True if any pattern matches all of `text`; SlowPatternError on timeout."""
    for pattern in patterns:
        try:
            if pattern.fullmatch(text, timeout=MATCH_TIMEOUT_SECONDS):
                return True
        except TimeoutError as exc:
            raise SlowPatternError(pattern.pattern) from exc
    return False
