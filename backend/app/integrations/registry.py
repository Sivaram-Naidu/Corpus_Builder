"""Framework registry: one place that reports every framework in the target
architecture, whether it is installed, and whether CorpusForge integrates it yet.

Docling (Phase 1) and IBM Data Prep Kit (Phase 2) have adapters with real
operations. The other entries are status probes only (installed? which version? hardware OK?) labelled with the
phase in which they are planned, so the UI never presents an unintegrated
framework as working."""

from __future__ import annotations

import importlib.metadata
import shutil
from dataclasses import dataclass

from app.integrations.base import FrameworkStatus
from app.integrations.docling_adapter import get_docling_adapter
from app.integrations.dpk_adapter import get_dpk_adapter
from app.integrations.environments import IsolatedEnvironment


@dataclass(frozen=True)
class PlannedFramework:
    name: str
    display_name: str
    package: str
    stages: tuple[str, ...]
    phase: str
    docs_url: str
    install_hint: str
    env_name: str | None = None  # isolated env name, if it will need one
    note: str | None = None


PLANNED: tuple[PlannedFramework, ...] = (
    PlannedFramework(
        name="hf_datasets",
        display_name="Hugging Face Datasets",
        package="datasets",
        stages=("transformation", "dataset_validation", "export"),
        phase="Phase 3",
        docs_url="https://huggingface.co/docs/datasets",
        install_hint="pip install datasets",
    ),
    PlannedFramework(
        name="synthetic_data_kit",
        display_name="Meta Synthetic Data Kit",
        package="synthetic-data-kit",
        stages=("synthetic_generation",),
        phase="Phase 4",
        docs_url="https://github.com/meta-llama/synthetic-data-kit",
        install_hint="python scripts/setup_engine.py synthetic-data-kit",
        env_name="synthetic-data-kit",
        note="CLI-driven (ingest/create/curate/save-as); needs an LLM endpoint "
        "(vLLM or an OpenAI-compatible API such as a local server).",
    ),
    PlannedFramework(
        name="datatrove",
        display_name="DataTrove",
        package="datatrove",
        stages=("deduplication", "filtering", "tokenization"),
        phase="Phase 6 (optional)",
        docs_url="https://github.com/huggingface/datatrove",
        install_hint="python scripts/setup_engine.py datatrove",
        env_name="datatrove",
        note="Optional large-scale engine; only used where it beats the DPK transforms.",
    ),
    PlannedFramework(
        name="unsloth",
        display_name="Unsloth",
        package="unsloth",
        stages=("training",),
        phase="Phase 7",
        docs_url="https://github.com/unslothai/unsloth",
        install_hint="See https://unsloth.ai/docs (requires an NVIDIA GPU with CUDA)",
        env_name="unsloth",
        note="Downstream training only. CorpusForge first exports Unsloth-compatible datasets.",
    ),
)


def _planned_status(fw: PlannedFramework) -> FrameworkStatus:
    version: str | None = None
    mode = "not-installed"
    if fw.env_name and IsolatedEnvironment(fw.env_name).exists():
        try:
            version = IsolatedEnvironment(fw.env_name).package_versions([fw.package]).get(fw.package)
            mode = "isolated-env" if version else "not-installed"
        except Exception:
            version = None
    if version is None:
        try:
            version = importlib.metadata.version(fw.package)
            mode = "in-process"
        except importlib.metadata.PackageNotFoundError:
            pass
    details: dict[str, object] = {}
    message = f"Not integrated yet (planned for {fw.phase})."
    if fw.name == "unsloth":
        has_nvidia = shutil.which("nvidia-smi") is not None
        details["nvidia_gpu_detected"] = has_nvidia
        if not has_nvidia:
            message += " No NVIDIA GPU detected on this machine, so local training is not possible here."
    return FrameworkStatus(
        name=fw.name,
        display_name=fw.display_name,
        available=version is not None,
        integrated=False,
        mode=mode,  # type: ignore[arg-type]
        version=version,
        stages=list(fw.stages),
        message=message + (f" {fw.note}" if fw.note else ""),
        install_hint=fw.install_hint,
        docs_url=fw.docs_url,
        phase=fw.phase,
        details=details,
    )


def native_parsers_status() -> FrameworkStatus:
    versions = {}
    for pkg in ("PyMuPDF", "python-docx", "pandas", "openpyxl", "beautifulsoup4"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return FrameworkStatus(
        name="native_parsers",
        display_name="Native parsers",
        available=all(versions.values()),
        integrated=True,
        mode="in-process",
        version=None,
        stages=["extraction"],
        message="PyMuPDF, python-docx, pandas, openpyxl and BeautifulSoup for TXT, Markdown, CSV, "
        "XLSX, JSON, JSONL and HTML, and as a lightweight fallback for PDF and DOCX.",
        details={"packages": versions},
    )


def all_framework_statuses(refresh: bool = False) -> list[FrameworkStatus]:
    statuses = [
        get_docling_adapter().status(refresh=refresh),
        native_parsers_status(),
        get_dpk_adapter().status(refresh=refresh),
    ]
    statuses.extend(_cached_planned(refresh))
    return statuses


_planned_cache: list[FrameworkStatus] | None = None


def _cached_planned(refresh: bool) -> list[FrameworkStatus]:
    global _planned_cache
    if refresh or _planned_cache is None:
        _planned_cache = [_planned_status(fw) for fw in PLANNED]
    return _planned_cache
