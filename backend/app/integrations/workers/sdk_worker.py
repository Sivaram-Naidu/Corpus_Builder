"""Meta Synthetic Data Kit worker. Runs inside the isolated `sdk` environment:

    <engines>/sdk/.venv/Scripts/python.exe -I sdk_worker.py request.json

Standalone on purpose (no `app` imports). Protocol: JSON request file in; one
JSON event per line on stdout; library output on stderr. CorpusForge hands over
cleaned documents as JSONL ({"document_id", "title", "contents"}) and gets one
JSONL line per generated example back ({"document_id", "kind", "question",
"answer", "reasoning", "rating"}).

What the kit does here:
  qa  - QAGenerator.generate_qa_pairs: paragraph-aware chunks, one prompt per
        chunk, batched requests, JSON (or regex fallback) parsing
  cot - COTGenerator.generate_cot_examples: question + step-by-step reasoning
        + answer
  judge - the kit's `qa_rating` prompt and `parse_ratings`, i.e. what its
        `curate` command does, but every pair keeps its score (the kit's own
        rate_qa_pairs drops low scores and can't map ratings back to pairs)

The API key arrives in the API_ENDPOINT_KEY environment variable (the kit's own
convention), never in the request file. The kit catches request errors inside
its batch loops and carries on silently, so the client is wrapped to count
failures and report the last one; a one-call check runs first so a wrong URL,
key or model fails the run straight away.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

# Library output must never corrupt the event stream on stdout.
_EVENTS = sys.stdout
sys.stdout = sys.stderr
os.environ.setdefault("SDK_VERBOSE", "false")

# The kit's prompts ask for "pairs" without saying how many; small models then
# write anything from 1 to 30. These keep the kit's wording and add the count
# (the generators already pass it to str.format) and a self-containedness rule.
QA_PROMPT = """Create {num_pairs} question-answer pairs from this text for LLM training.

Rules:
1. Questions must be about important facts in the text
2. Answers must be directly supported by the text
3. Each question must make sense on its own, without seeing the text
4. Return JSON format only:

[
  {{
    "question": "Question 1?",
    "answer": "Answer 1."
  }},
  {{
    "question": "Question 2?",
    "answer": "Answer 2."
  }}
]

Text:
{text}
"""

COT_PROMPT = """Create {num_examples} reasoning examples from this text that demonstrate chain-of-thought thinking.

Each example should have:
1. A question that requires step-by-step reasoning and makes sense without seeing the text
2. Reasoning steps that break the problem down, supported by the text
3. A concise final answer

Return JSON format only:

[
  {{
    "question": "Question about the text?",
    "reasoning": "Step 1: First, I need to consider...\\nStep 2: Then, I analyze...\\nStep 3: Finally, I can conclude...",
    "answer": "Final answer based on the reasoning."
  }}
]

Text:
{text}
"""


def emit(event: str, **payload: Any) -> None:
    _EVENTS.write(json.dumps({"event": event, **payload}, ensure_ascii=False, default=str) + "\n")
    _EVENTS.flush()


class CallStats:
    """Wraps the kit's LLMClient to count failed calls (the kit swallows them)."""

    def __init__(self, client: Any) -> None:
        self.calls = 0
        self.failures = 0
        self.last_error: str | None = None
        for name in ("chat_completion", "batch_completion"):
            setattr(client, name, self._wrap(getattr(client, name)))

    def _wrap(self, fn: Any) -> Any:
        def call(*args: Any, **kwargs: Any) -> Any:
            self.calls += 1
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                self.failures += 1
                self.last_error = f"{type(exc).__name__}: {str(exc)[:400]}"
                raise
        return call

    def snapshot(self) -> tuple[int, int]:
        return self.calls, self.failures


def write_config(request: dict[str, Any], work: Path) -> Path:
    import yaml
    from synthetic_data_kit.utils.config import load_config

    config = load_config(None)  # the kit's packaged defaults
    llm = request["llm"]
    gen = request["generation"]
    config["llm"] = {"provider": "api-endpoint"}
    config["api-endpoint"] = {
        "api_base": llm["base_url"], "api_key": None, "model": llm["model"],
        "max_retries": 2, "retry_delay": 2.0, "sleep_time": 0.1,
    }
    config["generation"].update({
        "temperature": gen["temperature"], "chunk_size": gen["chunk_chars"], "overlap": 200,
        "max_tokens": gen["max_tokens"], "batch_size": gen["batch_size"],
        "single_call_max_size": gen["chunk_chars"],
    })
    config["curate"].update({"batch_size": 5, "temperature": 0.1})
    config["prompts"]["qa_generation"] = QA_PROMPT
    config["prompts"]["cot_generation"] = COT_PROMPT
    path = work / "sdk_config.yaml"
    path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def _text(value: Any) -> str:
    if isinstance(value, list):  # some models return reasoning steps as a list
        value = "\n".join(str(v) for v in value)
    return value.strip() if isinstance(value, str) else ""


def clean_items(items: Any, kind: str, limit: int) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        question, answer = _text(item.get("question")), _text(item.get("answer"))
        if not question or not answer or question.lower() in seen:
            continue
        seen.add(question.lower())
        row = {"question": question, "answer": answer}
        if kind == "cot":
            row["reasoning"] = _text(item.get("reasoning"))
            if not row["reasoning"]:
                continue
        out.append(row)
        if len(out) >= limit:
            break
    return out


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def judge(client: Any, config: dict[str, Any], pairs: list[dict[str, str]]) -> list[float | None]:
    """A 1-10 score per pair (None where the judge gave no usable score)."""
    from synthetic_data_kit.utils.config import get_prompt
    from synthetic_data_kit.utils.llm_processing import parse_ratings

    template = get_prompt(config, "qa_rating")
    scores: list[float | None] = [None] * len(pairs)
    size = 5
    for start in range(0, len(pairs), size):
        batch = [{"question": p["question"], "answer": p["answer"]} for p in pairs[start:start + size]]
        try:
            response = client.chat_completion(
                [{"role": "system", "content": template.format(pairs=json.dumps(batch, indent=2, ensure_ascii=False))}],
                temperature=0.1,
            )
            rated = parse_ratings(response, batch)
        except Exception:
            continue  # counted by CallStats when it was the request; unparseable output stays unrated
        by_question = {_norm(str(r.get("question", ""))): r.get("rating") for r in rated if isinstance(r, dict)}
        for offset, pair in enumerate(batch):
            value = by_question.get(_norm(pair["question"]))
            if value is None and len(rated) == len(batch) and isinstance(rated[offset], dict):
                value = rated[offset].get("rating")  # same order, reworded question
            try:
                score = float(value)
            except (TypeError, ValueError):
                continue
            if 0 <= score <= 10:
                scores[start + offset] = round(score, 1)
    return scores


def main() -> None:
    request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    work = Path(request["work_dir"])
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    from synthetic_data_kit.generators.cot_generator import COTGenerator
    from synthetic_data_kit.generators.qa_generator import QAGenerator
    from synthetic_data_kit.models.llm_client import LLMClient
    from synthetic_data_kit.utils.config import load_config

    config_path = write_config(request, work)
    config = load_config(str(config_path))
    client = LLMClient(config_path=config_path)
    stats = CallStats(client)

    # Fail fast on a wrong URL, key or model name.
    started = time.monotonic()
    try:
        client.chat_completion([{"role": "user", "content": "Reply with the single word: ready"}],
                               temperature=0, max_tokens=8)
    except Exception as exc:
        raise RuntimeError(f"The model did not answer a test request: {stats.last_error or exc}") from exc
    emit("connected", model=request["llm"]["model"], seconds=round(time.monotonic() - started, 2))

    kind = request["kind"]
    gen = request["generation"]
    per_doc = int(gen["pairs_per_document"])
    use_judge = bool(request.get("judge"))
    generator = COTGenerator(client, config_path) if kind == "cot" else QAGenerator(client, config_path)

    docs = [json.loads(line) for line in Path(request["input_path"]).read_text(encoding="utf-8").splitlines()
            if line.strip()]
    out_path = Path(request["output_path"])
    totals = {"documents": len(docs), "with_pairs": 0, "pairs": 0, "failed_documents": 0, "rated": 0}
    with out_path.open("w", encoding="utf-8") as out:
        for index, doc in enumerate(docs):
            emit("document_started", index=index, total=len(docs), document_id=doc["document_id"],
                 title=doc.get("title", ""))
            doc_t0 = time.monotonic()
            calls_before, failures_before = stats.snapshot()
            text = doc["contents"]
            error: str | None = None
            try:
                if kind == "cot":
                    raw = generator.generate_cot_examples(text, num_examples=per_doc)
                else:
                    raw = generator.generate_qa_pairs(text, "", num_pairs=per_doc)
                pairs = clean_items(raw, kind, per_doc)
            except Exception as exc:
                pairs, error = [], f"{type(exc).__name__}: {str(exc)[:400]}"
            scores = judge(client, config, pairs) if use_judge and pairs else [None] * len(pairs)
            for pair, score in zip(pairs, scores):
                out.write(json.dumps({"document_id": doc["document_id"], "kind": kind, **pair,
                                      "rating": score}, ensure_ascii=False) + "\n")
            out.flush()
            calls, failures = stats.snapshot()
            failed_calls = failures - failures_before
            if failed_calls and not error:
                error = stats.last_error
            totals["pairs"] += len(pairs)
            totals["rated"] += sum(s is not None for s in scores)
            totals["with_pairs"] += bool(pairs)
            totals["failed_documents"] += bool(not pairs and (error or failed_calls))
            emit("document_done", index=index, total=len(docs), document_id=doc["document_id"],
                 pairs=len(pairs), rated=sum(s is not None for s in scores), calls=calls - calls_before,
                 failed_calls=failed_calls, error=error, seconds=round(time.monotonic() - doc_t0, 2))

    emit("finished", **totals, calls=stats.calls, failed_calls=stats.failures, last_error=stats.last_error,
         seconds=round(time.monotonic() - t0, 2))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # report, then exit non-zero
        traceback.print_exc()
        emit("fatal", error=f"{type(exc).__name__}: {exc}")
        sys.exit(1)
