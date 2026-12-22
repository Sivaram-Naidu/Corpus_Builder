"""Field names that mark instruction-tuning (SFT) data in structured records.

Shared by extraction (CSV/XLSX "auto" mode keeps question/answer tables as one
record per row instead of rendering them as markdown tables) and by dataset
formatting (auto-detecting which fields hold the prompt and the response)."""

from __future__ import annotations

from collections.abc import Iterable

PROMPT_FIELDS = ("instruction", "question", "prompt", "query", "q", "user", "human")
INPUT_FIELDS = ("input", "context")
RESPONSE_FIELDS = ("output", "answer", "response", "completion", "a", "assistant", "gpt", "target")
CHAT_FIELDS = ("messages", "conversations")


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
    return bool(has_prompt and find_field(names, RESPONSE_FIELDS))
