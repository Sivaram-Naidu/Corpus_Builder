"""IBM Data Prep Kit adapter (deduplication, quality annotation, language ID,
rule filtering).

DPK runs in the isolated `dpk` environment via `workers/dpk_worker.py`. The
application hands over cleaned documents as JSONL ({document_id, contents})
and receives one verdict per document ({status, duplicate_of, rejected_by,
signals}); Parquet and DPK's column conventions stay inside the worker."""

from __future__ import annotations

import json
import logging
import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.integrations.base import FrameworkAdapter, FrameworkStatus, IntegrationError
from app.integrations.environments import IsolatedEnvironment, _no_window

logger = logging.getLogger(__name__)

# Transforms CorpusForge uses, by the module that must import in the env.
TRANSFORMS = {
    "ededup": "Exact deduplication",
    "fdedup": "Fuzzy deduplication (MinHash/LSH)",
    "doc_quality": "Document quality statistics",
    "gopher_repetition_annotator": "Repetition statistics",
    "lang_id": "Language identification",
    "filter": "Rule filtering (DuckDB SQL)",
}
_PROBE_PACKAGES = ["data-prep-toolkit", "data-prep-toolkit-transforms", "pyarrow", "polars", "duckdb",
                   "fasttext-predict", "nltk", "numpy"]

ProgressHandler = Callable[[dict[str, Any]], None]


@dataclass
class DpkRunResult:
    verdicts: dict[str, dict[str, Any]]
    step_stats: dict[str, dict[str, Any]] = field(default_factory=dict)
    seconds: float | None = None


class DpkAdapter(FrameworkAdapter):
    name = "ibm_dpk"
    display_name = "IBM Data Prep Kit"
    docs_url = "https://github.com/data-prep-kit/data-prep-kit"
    stages = ("deduplication", "filtering")

    def __init__(self) -> None:
        super().__init__()
        self.env = IsolatedEnvironment("dpk")
        # One DPK run at a time (fuzzy dedup holds all signatures in memory).
        self._run_lock = threading.Lock()

    def _probe(self) -> FrameworkStatus:
        settings = get_settings()
        base = dict(
            name=self.name, display_name=self.display_name, integrated=True, phase="Phase 2",
            stages=list(self.stages), docs_url=self.docs_url,
            install_hint="python scripts/setup_engine.py dpk --prefetch-models",
        )
        if not self.env.exists():
            return FrameworkStatus(
                **base, available=False, mode="not-installed",
                message="The isolated IBM Data Prep Kit environment is not installed. Curation falls back "
                "to the native engine: exact dedup and word-count/language rules only.",
            )
        try:
            versions = self.env.package_versions(_PROBE_PACKAGES)
            modules = self._importable([f"dpk_{m}" for m in TRANSFORMS])
        except Exception as exc:
            return FrameworkStatus(
                **base, available=False, mode="isolated-env",
                message=f"The IBM Data Prep Kit environment exists but could not be inspected: {exc}",
            )
        missing = [m for m in TRANSFORMS if not modules.get(f"dpk_{m}")]
        model = settings.dpk_langid_model_path
        nltk_ready = (settings.dpk_nltk_data_dir / "tokenizers" / "punkt_tab").is_dir()
        details = {
            "packages": versions,
            "transforms": {m: {"label": label, "importable": bool(modules.get(f"dpk_{m}"))}
                           for m, label in TRANSFORMS.items()},
            "langid_model": str(model) if model.is_file() else None,
            "nltk_data": str(settings.dpk_nltk_data_dir) if nltk_ready else None,
            "python": str(self.env.python),
        }
        if not versions.get("data-prep-toolkit-transforms") or missing:
            return FrameworkStatus(
                **base, available=False, mode="isolated-env", version=versions.get("data-prep-toolkit-transforms"),
                message="IBM Data Prep Kit is installed but these transforms are missing or fail to import: "
                f"{', '.join(missing) or 'all'}. Re-run the setup script.", details=details,
            )
        message = ("Exact and fuzzy deduplication, document quality and repetition statistics, "
                   "fastText language ID and SQL rule filtering. Runs locally on CPU.")
        problems = []
        if not model.is_file():
            problems.append("the language-ID model is missing")
        if not nltk_ready:
            problems.append("the NLTK tokenizer data is missing (repetition rules would download it)")
        if problems:
            message += " Warning: " + "; ".join(problems) + ". Run the setup script with --prefetch-models."
        return FrameworkStatus(
            **base, available=model.is_file(), mode="isolated-env",
            version=versions["data-prep-toolkit-transforms"], message=message, details=details,
        )

    def _importable(self, modules: list[str]) -> dict[str, bool]:
        code = (
            "import importlib,json,sys\nout={}\n"
            "for m in sys.argv[1:]:\n"
            "    try: importlib.import_module(m); out[m]=True\n"
            "    except Exception: out[m]=False\n"
            "print(json.dumps(out))\n"
        )
        result = subprocess.run(
            [str(self.env.python), "-I", "-c", code, *modules],
            capture_output=True, text=True, timeout=180, **_no_window(),
        )
        if result.returncode != 0:
            raise IntegrationError(result.stderr.strip()[-500:])
        return json.loads(result.stdout.strip().splitlines()[-1])

    def run(
        self,
        input_path: Path,
        output_path: Path,
        work_dir: Path,
        steps: dict[str, Any],
        on_progress: ProgressHandler | None = None,
    ) -> DpkRunResult:
        """Run the requested DPK steps over a JSONL hand-off file. Raises
        IntegrationError if the worker fails (curation is all-or-nothing:
        partial dedup results would be misleading)."""
        self.require()
        settings = get_settings()
        if steps.get("lang_id") is not None:
            steps["lang_id"] = {"model_path": str(settings.dpk_langid_model_path)}
        step_stats: dict[str, dict[str, Any]] = {}
        finished: dict[str, Any] = {}
        fatal: list[str] = []

        def handle(event: dict[str, Any]) -> None:
            kind = event.get("event")
            if kind == "step_done":
                step_stats[event["step"]] = {**event.get("stats", {}), "seconds": event.get("seconds")}
            elif kind == "finished":
                finished.update(event)
            elif kind == "fatal":
                fatal.append(str(event.get("error")))
            if on_progress is not None:
                on_progress(event)

        env = {
            "NLTK_DATA": str(settings.dpk_nltk_data_dir),
            "DPK_LOG_LEVEL": "WARNING",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "OMP_NUM_THREADS": "4",
        }
        request = {
            "input_path": str(input_path), "output_path": str(output_path),
            "work_dir": str(work_dir), "steps": steps,
        }
        if on_progress is not None and self._run_lock.locked():
            on_progress({"event": "waiting"})
        with self._run_lock:
            try:
                self.env.run_worker("dpk_worker.py", request, on_event=handle,
                                    timeout=settings.dpk_timeout_seconds, extra_env=env)
            except IntegrationError as exc:
                raise IntegrationError(f"IBM Data Prep Kit failed: {fatal[0] if fatal else exc.message}") from exc
        if not output_path.is_file():
            raise IntegrationError("IBM Data Prep Kit finished without writing its results.")
        verdicts: dict[str, dict[str, Any]] = {}
        with output_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    verdicts[row.pop("document_id")] = row
        return DpkRunResult(verdicts=verdicts, step_stats=step_stats, seconds=finished.get("seconds"))


@lru_cache
def get_dpk_adapter() -> DpkAdapter:
    return DpkAdapter()
