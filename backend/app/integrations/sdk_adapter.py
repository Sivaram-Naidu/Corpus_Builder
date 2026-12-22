"""Meta Synthetic Data Kit adapter (question/answer and chain-of-thought
generation, LLM-as-judge rating).

The kit runs in the isolated `sdk` environment via `workers/sdk_worker.py`. It
never runs a model itself: it calls the OpenAI-compatible endpoint configured
in Settings (a cloud API, or a local server such as Ollama). The application
hands over cleaned documents as JSONL and receives one JSONL line per example;
the kit's folder layout and file formats stay inside the worker."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.integrations.base import FrameworkAdapter, FrameworkStatus, IntegrationError
from app.integrations.environments import IsolatedEnvironment

_PROBE_PACKAGES = ["synthetic-data-kit", "openai", "pyyaml"]

ProgressHandler = Callable[[dict[str, Any]], None]


@dataclass
class SdkRunResult:
    pairs: list[dict[str, Any]]
    totals: dict[str, Any] = field(default_factory=dict)
    documents: dict[str, dict[str, Any]] = field(default_factory=dict)  # per-document outcome


class SdkAdapter(FrameworkAdapter):
    name = "synthetic_data_kit"
    display_name = "Meta Synthetic Data Kit"
    docs_url = "https://github.com/meta-llama/synthetic-data-kit"
    stages = ("synthetic_generation", "synthetic_judging")

    def __init__(self) -> None:
        super().__init__()
        self.env = IsolatedEnvironment("sdk")
        self._run_lock = threading.Lock()  # one generation run at a time (local models are single-user)

    def _probe(self) -> FrameworkStatus:
        base = dict(
            name=self.name, display_name=self.display_name, integrated=True, phase="Phase 4",
            stages=list(self.stages), docs_url=self.docs_url,
            install_hint="python scripts/setup_engine.py sdk",
        )
        if not self.env.exists():
            return FrameworkStatus(**base, available=False, mode="not-installed",
                                   message="The isolated Synthetic Data Kit environment is not installed. "
                                   "Synthetic Q&A generation is unavailable; everything else works.")
        try:
            versions = self.env.package_versions(_PROBE_PACKAGES)
        except Exception as exc:
            return FrameworkStatus(**base, available=False, mode="isolated-env",
                                   message=f"The Synthetic Data Kit environment could not be inspected: {exc}")
        version = versions.get("synthetic-data-kit")
        if not version:
            return FrameworkStatus(**base, available=False, mode="isolated-env", details={"packages": versions},
                                   message="The environment exists but synthetic-data-kit is missing. "
                                   "Re-run the setup script.")
        return FrameworkStatus(
            **base, available=True, mode="isolated-env", version=version,
            message="Question/answer and chain-of-thought generation from cleaned documents, rated by an "
            "LLM judge, with a human review queue. Uses the model set in Settings → Language model "
            "(a cloud API or a local server such as Ollama).",
            details={"packages": versions, "python": str(self.env.python)},
        )

    def run(
        self,
        input_path: Path,
        output_path: Path,
        work_dir: Path,
        *,
        base_url: str,
        model: str,
        api_key: str | None,
        local: bool,
        kind: str,
        pairs_per_document: int,
        chunk_chars: int,
        temperature: float,
        judge: bool,
        on_progress: ProgressHandler | None = None,
    ) -> SdkRunResult:
        """Generate examples for every document in the JSONL hand-off file.
        Per-document failures are reported, not raised; a model that can't be
        reached (or a crashed worker) raises IntegrationError."""
        self.require()
        settings = get_settings()
        totals: dict[str, Any] = {}
        documents: dict[str, dict[str, Any]] = {}
        fatal: list[str] = []

        def handle(event: dict[str, Any]) -> None:
            kind_ = event.get("event")
            if kind_ == "document_done":
                documents[event["document_id"]] = {k: event.get(k) for k in
                                                   ("pairs", "rated", "failed_calls", "error", "seconds")}
            elif kind_ == "finished":
                totals.update({k: v for k, v in event.items() if k != "event"})
            elif kind_ == "fatal":
                fatal.append(str(event.get("error")))
            if on_progress is not None:
                on_progress(event)

        request = {
            "input_path": str(input_path), "output_path": str(output_path), "work_dir": str(work_dir),
            "llm": {"base_url": base_url, "model": model},
            "kind": kind, "judge": judge,
            "generation": {
                "pairs_per_document": pairs_per_document, "chunk_chars": chunk_chars,
                "temperature": temperature, "max_tokens": 2048,
                # A local CPU server answers one request at a time: sending a batch
                # only queues requests until they time out.
                "batch_size": 1 if local else 8,
            },
        }
        env = {"API_ENDPOINT_KEY": api_key or "not-needed", "SDK_VERBOSE": "false",
               "HF_HUB_DISABLE_TELEMETRY": "1"}
        if on_progress is not None and self._run_lock.locked():
            on_progress({"event": "waiting"})
        with self._run_lock:
            try:
                self.env.run_worker("sdk_worker.py", request, on_event=handle,
                                    timeout=settings.sdk_timeout_seconds, extra_env=env)
            except IntegrationError as exc:
                raise IntegrationError(f"Synthetic Data Kit failed: {fatal[0] if fatal else exc.message}") from exc
        pairs: list[dict[str, Any]] = []
        if output_path.is_file():
            with output_path.open("r", encoding="utf-8") as fh:
                pairs = [json.loads(line) for line in fh if line.strip()]
        return SdkRunResult(pairs=pairs, totals=totals, documents=documents)


@lru_cache
def get_sdk_adapter() -> SdkAdapter:
    return SdkAdapter()
