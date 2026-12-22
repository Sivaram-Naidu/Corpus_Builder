"""Field names that mark instruction-tuning (SFT), preference (DPO) and evaluation
data in structured records.

Shared by extraction (CSV/XLSX "auto" mode keeps question/answer tables as one
record per row instead of rendering them as markdown tables) and by dataset
formatting (auto-detecting which fields hold the prompt and the response)."""

from __future__ import annotations

from collections.abc import Iterable

PROMPT_FIELDS = ("instruction", "question", "prompt", "query", "q", "user", "human")
INPUT_FIELDS = ("input", "context")
RESPONSE_FIELDS = ("output", "answer", "response", "completion", "a", "assistant", "gpt", "target",
                   "expected_output", "expected_answer", "expected", "ideal", "reference_answer")
CHAT_FIELDS = ("messages", "conversations")
# Preference data (TRL / Anthropic HH / UltraFeedback style).
CHOSEN_FIELDS = ("chosen", "preferred", "preferred_output", "chosen_response", "better", "winner")
REJECTED_FIELDS = ("rejected", "non_preferred", "non_preferred_output", "rejected_response", "worse", "loser")


def find_field(names: Iterable[str], candidates: tuple[str, ...]) -> str | None:
    """The first name (original spelling) matching a candidate, case-insensitively."""
    lowered = {str(n).strip().lower(): n for n in names}
    for candidate in candidates:
        if candidate in lowered:
            return lowered[candidate]
    return None


def looks_like_sft(names: Iterable[str]) -> bool:
    names = list(names)
    has_prompt = find_field(names, PROMPT_FIELDS) or find_field(names, INPUT_FIELDS)
    if find_field(names, CHOSEN_FIELDS) and find_field(names, REJECTED_FIELDS):
        return True  # preference rows: keep one record per row
    return bool(has_prompt and find_field(names, RESPONSE_FIELDS))
