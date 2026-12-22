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

import re
from dataclasses import dataclass, field
from typing import Any

from app.schemas.curation import CleaningOptions
from app.schemas.dataset import DPO_FORMATS, EVAL_FORMATS, DatasetRequest
from app.services.cleaning import clean_text
from app.utils.sft_fields import (
    CHAT_FIELDS, CHOSEN_FIELDS, INPUT_FIELDS, PROMPT_FIELDS, REJECTED_FIELDS, RESPONSE_FIELDS, find_field,
)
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
    "no_preference_fields": "No chosen and rejected fields found",
    "no_prompt": "Chosen and rejected share no prompt (and no prompt field was found)",
    "same_answers": "Chosen and rejected are identical",
    "not_edited": "Approved pair was never edited, so it has no rejected answer",
    "held_out": "Held out for one of this project's evaluation sets",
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
    if request.format in DPO_FORMATS:
        _preference_document(document_id, source_file, record, request, result)
        return

    chat = _chat_from_record(record)
    if chat == "bad":
        result.skip("bad_messages")
        return
    if isinstance(chat, list):
        if not valid_chat(chat):
            result.skip("bad_messages")
            return
        result.detected_fields["messages"] = result.detected_fields.get("messages", 0) + 1
        if request.format in EVAL_FORMATS:
            turns = [m for m in chat if m["role"] != "system"]
            result.rows.append(Row(_eval_row(document_id, _render_turns(turns[:-1]), turns[-1]["content"]),
                                   document_id, source_file))
            return
        if request.system_prompt and chat[0]["role"] != "system":
            chat = [{"role": "system", "content": request.system_prompt}, *chat]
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
    if request.format in EVAL_FORMATS:
        prompt = f"{instruction}\n\n{extra}" if extra else instruction
        result.rows.append(Row(_eval_row(document_id, prompt, output), document_id, source_file))
        return
    result.rows.append(Row(_pair_to_format(instruction, extra, output, request), document_id, source_file))


SYNTHETIC_LABEL = "synthetic pairs (approved)"


def _with_reasoning(kind: str, reasoning: str | None, answer: str) -> str:
    if kind == "cot" and reasoning and reasoning.strip():
        return f"{reasoning.strip()}\n\nAnswer: {answer}"
    return answer


def format_synthetic_pair(
    pair_id: str, document_id: str | None, source_file: str, kind: str, question: str, answer: str,
    reasoning: str | None, request: DatasetRequest, result: FormatResult,
    original_answer: str | None = None, original_reasoning: str | None = None,
) -> None:
    """An approved synthetic pair as a row. Chain-of-thought pairs put the
    reasoning before the final answer in the response. Rows keep their source
    document as split group, so they land in the same split as its own rows.

    Preference rows come only from pairs a person corrected: the edited answer is
    `chosen` and the model's original is `rejected` (a real human preference).
    Evaluation rows use the final answer as the expected output."""
    question, answer = question.strip(), answer.strip()
    group = document_id or f"synthetic:{pair_id}"
    if request.format in EVAL_FORMATS:
        if not question or not answer:
            result.skip("empty_field")
            return
        result.detected_fields[SYNTHETIC_LABEL] = result.detected_fields.get(SYNTHETIC_LABEL, 0) + 1
        result.rows.append(Row(_eval_row(f"synthetic:{pair_id}", question, answer), group, source_file,
                               synthetic_pair_id=pair_id))
        return
    if request.format in DPO_FORMATS:
        if original_answer is None:
            result.skip("not_edited")
            return
        chosen = _with_reasoning(kind, reasoning, answer)
        rejected = _with_reasoning(kind, original_reasoning if original_reasoning is not None else reasoning,
                                   original_answer.strip())
        if not question or not chosen or not rejected:
            result.skip("empty_field")
            return
        if chosen == rejected:
            result.skip("same_answers")
            return
        label = "synthetic pairs (your edit vs. model's original)"
        result.detected_fields[label] = result.detected_fields.get(label, 0) + 1
        result.rows.append(Row(_preference_to_format([{"role": "user", "content": question}], chosen, rejected,
                                                     request), group, source_file, synthetic_pair_id=pair_id))
        return
    answer = _with_reasoning(kind, reasoning, answer)
    if not question or not answer:
        result.skip("empty_field")
        return
    if len(question) + len(answer) < request.min_chars:
        result.skip("too_short")
        return
    result.detected_fields[SYNTHETIC_LABEL] = result.detected_fields.get(SYNTHETIC_LABEL, 0) + 1
    result.rows.append(Row(_pair_to_format(question, "", answer, request), group, source_file,
                           synthetic_pair_id=pair_id))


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


# --------------------------------------------------------------------------- #
# Evaluation and preference rows (Phase 5)
# --------------------------------------------------------------------------- #

def _render_turns(turns: list[dict[str, str]]) -> str:
    """A conversation as one prompt string (a single user turn stays as-is)."""
    if len(turns) == 1:
        return turns[0]["content"]
    return "\n\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in turns)


def _eval_row(row_id: str, prompt: str, expected: str) -> dict[str, Any]:
    return {"id": row_id, "input": prompt, "expected_output": expected}


def _preference_to_format(
    prompt: list[dict[str, str]], chosen: str, rejected: str, request: DatasetRequest,
    prompt_text: str | None = None,
) -> dict[str, Any]:
    """TRL preference row with an explicit prompt (the form TRL recommends).
    `prompt_text`, when given, is the standard format's prompt verbatim (a
    Human/Assistant transcript keeps its own markers)."""
    if request.format == "dpo_conversational":
        if request.system_prompt and prompt[0]["role"] != "system":
            prompt = [{"role": "system", "content": request.system_prompt}, *prompt]
        return {"prompt": prompt, "chosen": [{"role": "assistant", "content": chosen}],
                "rejected": [{"role": "assistant", "content": rejected}]}
    if prompt_text is not None:
        return {"prompt": prompt_text, "chosen": chosen, "rejected": rejected}
    turns = [m for m in prompt if m["role"] != "system"]
    return {"prompt": _render_turns(turns), "chosen": chosen, "rejected": rejected}


def _as_messages(value: Any) -> list[dict[str, str]] | None:
    """A list of {role, content} (or ShareGPT {from, value}) messages, else None."""
    if not isinstance(value, list) or not value:
        return None
    out = []
    for item in value:
        if not isinstance(item, dict):
            return None
        role = item.get("role", item.get("from"))
        content = item.get("content", item.get("value"))
        role = _SHAREGPT_ROLES.get(str(role).strip().lower()) if role is not None else None
        if role is None or not isinstance(content, str):
            return None
        out.append({"role": role, "content": _clean_field(content)})
    return out


_HH_MARKER = "Assistant:"
_HH_TURN = re.compile(r"(?:^|\n\n)[ \t]*(Human|Assistant):")


def _hh_turns(text: str) -> list[tuple[str, str, int]] | None:
    """Split a "\n\nHuman: ... \n\nAssistant: ..." transcript into (role, content,
    offset where the content starts) turns, or None if it is not one."""
    marks = list(_HH_TURN.finditer(text))
    if len(marks) < 2 or text[:marks[0].start()].strip():
        return None
    turns = []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        turns.append(("user" if m.group(1) == "Human" else "assistant", text[m.end():end].strip(), m.end()))
    return turns


def _split_shared(a: list[Any], b: list[Any]) -> int:
    """How many leading items two conversations share (never all of either)."""
    shared = 0
    while shared < min(len(a), len(b)) - 1 and a[shared] == b[shared]:
        shared += 1
    return shared


def _preference_document(
    document_id: str, source_file: str, record: dict[str, Any], request: DatasetRequest, result: FormatResult,
) -> None:
    """One preference row from a record that already holds a real preference:
    an explicit prompt with chosen/rejected (text or messages), or chosen/rejected
    full conversations with a shared prefix (implicit prompt, Anthropic HH style)."""
    names = list(record.keys())
    mapping = request.fields
    chosen_key = mapping.chosen or find_field(names, CHOSEN_FIELDS)
    rejected_key = mapping.rejected or find_field(names, REJECTED_FIELDS)
    if chosen_key not in record or rejected_key not in record:
        result.skip("no_preference_fields")
        return
    prompt_key = mapping.instruction or find_field(names, PROMPT_FIELDS) or find_field(names, INPUT_FIELDS)
    raw_prompt = record.get(prompt_key) if prompt_key in record else None
    chosen_raw, rejected_raw = record[chosen_key], record[rejected_key]

    prompt: list[dict[str, str]] | None
    prompt_text: str | None = None  # dpo_standard prompt kept verbatim (transcripts)
    chosen_msgs, rejected_msgs = _as_messages(chosen_raw), _as_messages(rejected_raw)
    if chosen_msgs is not None and rejected_msgs is not None:
        # The shared beginning of both conversations is the prompt. Datasets with an explicit
        # prompt field often repeat it there too (UltraFeedback), so strip it either way.
        shared = _split_shared(chosen_msgs, rejected_msgs)
        prefix = chosen_msgs[:shared]
        chosen_msgs, rejected_msgs = chosen_msgs[shared:], rejected_msgs[shared:]
        if prefix:
            prompt = prefix
        elif raw_prompt is not None:
            prompt = _as_messages(raw_prompt) or [{"role": "user", "content": _clean_field(raw_prompt)}]
        else:
            prompt = None
        tail_ok = all(m["role"] == "assistant" for m in chosen_msgs + rejected_msgs)
        chosen = "\n\n".join(m["content"] for m in chosen_msgs) if tail_ok else ""
        rejected = "\n\n".join(m["content"] for m in rejected_msgs) if tail_ok else ""
        if not tail_ok:
            result.skip("bad_messages")
            return
    elif isinstance(chosen_raw, str) and isinstance(rejected_raw, str):
        chosen, rejected = _clean_field(chosen_raw), _clean_field(rejected_raw)
        if raw_prompt is not None:
            prompt = _as_messages(raw_prompt) or [{"role": "user", "content": _clean_field(raw_prompt)}]
        elif (ct := _hh_turns(chosen)) and (rt := _hh_turns(rejected)) and (
                shared := _split_shared([t[:2] for t in ct], [t[:2] for t in rt])) and all(
                t[0] == "assistant" for t in ct[shared:] + rt[shared:]):
            # Human/Assistant transcript: shared turns are the prompt, the differing last turn the answers.
            prompt = [{"role": role, "content": content} for role, content, _ in ct[:shared]]
            prompt_text = chosen[:ct[shared][2]].strip()
            chosen = "\n\n".join(t[1] for t in ct[shared:])
            rejected = "\n\n".join(t[1] for t in rt[shared:])
        else:  # other transcripts: cut after the last shared "Assistant:" marker
            common = 0
            while common < min(len(chosen), len(rejected)) and chosen[common] == rejected[common]:
                common += 1
            cut = chosen.rfind(_HH_MARKER, 0, common)
            if cut < 0:
                result.skip("no_prompt")
                return
            cut += len(_HH_MARKER)
            prompt = [{"role": "user", "content": chosen[:cut].strip()}]
            chosen, rejected = chosen[cut:].strip(), rejected[cut:].strip()
    else:
        result.skip("bad_messages")
        return

    if not prompt or not any(m["content"].strip() for m in prompt):
        result.skip("no_prompt")
        return
    if not chosen or not rejected:
        result.skip("empty_field")
        return
    if chosen == rejected:
        result.skip("same_answers")
        return
    label = f"{prompt_key or 'shared prompt'} → {chosen_key} / {rejected_key}"
    result.detected_fields[label] = result.detected_fields.get(label, 0) + 1
    result.rows.append(Row(_preference_to_format(prompt, chosen, rejected, request, prompt_text), document_id, source_file))
