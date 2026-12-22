"""Turn documents into training rows for one dataset format.

CPT rows come from document text (split at paragraph boundaries so each row
fits a training context). SFT rows come from the structured record that
extraction keeps in ``metadata.record`` for CSV/XLSX rows and JSON/JSONL
records: either an existing chat (``messages`` / ShareGPT ``conversations``)
or a prompt field plus a response field.

Every row carries provenance (document, source file, chunk) that is written
next to the training files, never into them: trainers such as managed
fine-tuning APIs reject unknown keys."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.schemas.curation import CleaningOptions
from app.schemas.dataset import DatasetRequest
from app.services.cleaning import clean_text
from app.utils.sft_fields import CHAT_FIELDS, INPUT_FIELDS, PROMPT_FIELDS, RESPONSE_FIELDS, find_field
from app.utils.text import split_long_text

# SFT fields come straight from the uploaded record: repair encoding and
# whitespace, but never drop "boilerplate" lines from an answer.
_FIELD_CLEANING = CleaningOptions(remove_boilerplate=False)
_SHAREGPT_ROLES = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant",
                   "model": "assistant", "bot": "assistant", "system": "system"}

# Reasons a document yields no row (shown in the build report).
SKIP_LABELS: dict[str, str] = {
    "no_record": "Not a structured record (SFT needs CSV/XLSX rows or JSON/JSONL records)",
    "no_sft_fields": "No prompt and response fields found",
    "empty_field": "Prompt or response is empty",
    "bad_messages": "Chat messages are malformed (roles must alternate user/assistant and end with assistant)",
    "too_short": "Shorter than the minimum length",
    "duplicate_row": "Exact copy of an earlier row",
}


@dataclass
class Row:
    data: dict[str, Any]
    document_id: str
    source_file: str
    chunk: int = 0
    chunks: int = 1
    synthetic_pair_id: str | None = None  # set for approved synthetic pairs (Phase 4)

    @property
    def provenance(self) -> dict[str, Any]:
        out = {"document_id": self.document_id, "source_file": self.source_file,
               "chunk": self.chunk, "chunks": self.chunks}
        if self.synthetic_pair_id:
            out["synthetic_pair_id"] = self.synthetic_pair_id
        return out


@dataclass
class FormatResult:
    rows: list[Row] = field(default_factory=list)
    skipped: dict[str, int] = field(default_factory=dict)
    detected_fields: dict[str, int] = field(default_factory=dict)  # "question -> answer": n

    def skip(self, reason: str) -> None:
        self.skipped[reason] = self.skipped.get(reason, 0) + 1


def _clean_field(value: Any) -> str:
    if value is None:
        return ""
    text = value if isinstance(value, str) else str(value)
    return clean_text(text, _FIELD_CLEANING).text.strip()


def _chat_from_record(record: dict[str, Any]) -> list[dict[str, str]] | None | str:
    """Existing chat in the record: list of messages, None if there is none,
    or "bad" when present but unusable."""
    key = find_field(record.keys(), CHAT_FIELDS)
    if key is None:
        return None
    raw = record[key]
    if not isinstance(raw, list) or not raw:
        return "bad"
    messages: list[dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            return "bad"
        role = item.get("role", item.get("from"))
        content = item.get("content", item.get("value"))
        role = _SHAREGPT_ROLES.get(str(role).strip().lower()) if role is not None else None
        if role is None or not isinstance(content, str):
            return "bad"
        messages.append({"role": role, "content": _clean_field(content)})
    return messages


def valid_chat(messages: list[dict[str, str]]) -> bool:
    """System prompt optional, then user/assistant alternating, ending with the
    assistant, no empty turns. (What chat templates and trainers expect.)"""
    turns = messages[1:] if messages and messages[0]["role"] == "system" else messages
    if len(turns) < 2 or turns[-1]["role"] != "assistant":
        return False
    for index, message in enumerate(turns):
        if message["role"] != ("user" if index % 2 == 0 else "assistant") or not message["content"].strip():
            return False
    return True


def _pair_from_record(record: dict[str, Any], request: DatasetRequest) -> tuple[str, str, str, str] | None:
    """(instruction, input, output, label) or None when the fields are missing."""
    mapping = request.fields
    names = list(record.keys())
    instruction_key = mapping.instruction or find_field(names, PROMPT_FIELDS)
    input_key = mapping.input or find_field(names, INPUT_FIELDS)
    output_key = mapping.output or find_field(names, RESPONSE_FIELDS)
    if instruction_key is None and input_key is not None and not mapping.input:
        instruction_key, input_key = input_key, None  # {"input": ..., "output": ...}
    if instruction_key == input_key:
        input_key = None
    if instruction_key not in record or output_key not in record:
        return None
    label = f"{instruction_key}{f' + {input_key}' if input_key in record else ''} → {output_key}"
    return (
        _clean_field(record.get(instruction_key)),
        _clean_field(record.get(input_key)) if input_key in record else "",
        _clean_field(record.get(output_key)),
        label,
    )


def format_document(
    document_id: str, source_file: str, content: str, metadata: dict[str, Any],
    request: DatasetRequest, result: FormatResult,
) -> None:
    """Append this document's rows (or a skip reason) to `result`."""
    if request.format == "cpt_text":
        parts = [p.strip() for p in split_long_text(content.strip(), request.chunk_chars) if p.strip()]
        kept = [p for p in parts if len(p) >= request.min_chars]
        if not kept:
            result.skip("too_short")
            return
        for index, part in enumerate(kept):
            result.rows.append(Row({"text": part}, document_id, source_file, index, len(kept)))
        return

    record = metadata.get("record")
    if not isinstance(record, dict):
        result.skip("no_record")
        return

    chat = _chat_from_record(record)
    if chat == "bad":
        result.skip("bad_messages")
        return
    if isinstance(chat, list):
        if not valid_chat(chat):
            result.skip("bad_messages")
            return
        if request.system_prompt and chat[0]["role"] != "system":
            chat = [{"role": "system", "content": request.system_prompt}, *chat]
        result.detected_fields["messages"] = result.detected_fields.get("messages", 0) + 1
        result.rows.append(Row(_chat_to_format(chat, request), document_id, source_file))
        return

    pair = _pair_from_record(record, request)
    if pair is None:
        result.skip("no_sft_fields")
        return
    instruction, extra, output, label = pair
    if not instruction or not output:
        result.skip("empty_field")
        return
    if len(instruction) + len(extra) + len(output) < request.min_chars:
        result.skip("too_short")
        return
    result.detected_fields[label] = result.detected_fields.get(label, 0) + 1
    result.rows.append(Row(_pair_to_format(instruction, extra, output, request), document_id, source_file))


SYNTHETIC_LABEL = "synthetic pairs (approved)"


def format_synthetic_pair(
    pair_id: str, document_id: str | None, source_file: str, kind: str, question: str, answer: str,
    reasoning: str | None, request: DatasetRequest, result: FormatResult,
) -> None:
    """An approved synthetic pair as a training row. Chain-of-thought pairs put the
    reasoning before the final answer in the response. Rows keep their source
    document as split group, so they land in the same split as its own rows."""
    question, answer = question.strip(), answer.strip()
    if kind == "cot" and reasoning and reasoning.strip():
        answer = f"{reasoning.strip()}\n\nAnswer: {answer}"
    if not question or not answer:
        result.skip("empty_field")
        return
    if len(question) + len(answer) < request.min_chars:
        result.skip("too_short")
        return
    result.detected_fields[SYNTHETIC_LABEL] = result.detected_fields.get(SYNTHETIC_LABEL, 0) + 1
    result.rows.append(Row(_pair_to_format(question, "", answer, request), document_id or f"synthetic:{pair_id}",
                           source_file, synthetic_pair_id=pair_id))


def _pair_to_format(instruction: str, extra: str, output: str, request: DatasetRequest) -> dict[str, Any]:
    prompt = f"{instruction}\n\n{extra}" if extra else instruction
    if request.format == "sft_alpaca":
        return {"instruction": instruction, "input": extra, "output": output}
    if request.format == "sft_prompt_completion":
        return {"prompt": prompt, "completion": output}
    messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": output}]
    if request.system_prompt:
        messages.insert(0, {"role": "system", "content": request.system_prompt})
    return {"messages": messages}


def _chat_to_format(chat: list[dict[str, str]], request: DatasetRequest) -> dict[str, Any]:
    """A multi-turn chat in the requested SFT format. Non-chat formats take the
    conversation up to the final answer as the prompt."""
    if request.format == "sft_messages":
        return {"messages": chat}
    turns = [m for m in chat if m["role"] != "system"]
    history = "\n\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in turns[:-1])
    prompt = turns[0]["content"] if len(turns) == 2 else history
    if request.format == "sft_alpaca":
        # Alpaca has no system role; its `input` is extra context, not a system prompt.
        return {"instruction": prompt, "input": "", "output": turns[-1]["content"]}
    return {"prompt": prompt, "completion": turns[-1]["content"]}
