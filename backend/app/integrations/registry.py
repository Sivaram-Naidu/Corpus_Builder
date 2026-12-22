"""Framework registry: one place that reports every framework in the target
architecture, whether it is installed, and whether CorpusForge integrates it yet.

Docling (Phase 1), IBM Data Prep Kit (Phase 2) and Hugging Face Datasets
(Phase 3) are integrated with real operations. The other entries are status probes only (installed? which version? hardware OK?) labelled with the
phase in which they are planned, so the UI never presents an unintegrated
framework as working."""

from __future__ import annotations

import importlib.metadata
import platform
import shutil
import sys
from dataclasses import dataclass

from app.integrations.base import FrameworkStatus
from app.integrations.docling_adapter import get_docling_adapter
from app.integrations.dpk_adapter import get_dpk_adapter
from app.integrations.environments import IsolatedEnvironment
from app.integrations.hf_datasets_adapter import hf_datasets_status
from app.integrations.sdk_adapter import get_sdk_adapter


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


def training_kits_status() -> FrameworkStatus:
    """Phase 7: CorpusForge writes training kits; the training itself runs where the GPU is."""
    from app.services.training.presets import MLX_LM_VERSION

    has_nvidia = shutil.which("nvidia-smi") is not None
    apple_silicon = sys.platform == "darwin" and platform.machine() == "arm64"
    here = ("This machine can run MLX kits." if apple_silicon else
            "This machine can run Unsloth kits." if has_nvidia else
            "This machine has no NVIDIA GPU and is not an Apple Silicon Mac: run kits on a Mac, a GPU machine or Colab.")
    return FrameworkStatus(
        name="training_kits",
        display_name="Training kits: MLX LM & Unsloth/TRL",
        available=True,
        integrated=True,
        mode="generated-kit",
        version=f"MLX LM {MLX_LM_VERSION}",
        stages=["training_handoff"],
        message=("Writes a ready-to-run kit per dataset: MLX LM LoRA configs and scripts for Apple Silicon Macs, "
                 "Unsloth/TRL scripts and a Colab notebook for NVIDIA GPUs, GGUF export for Ollama and evaluation. "
                 "Nothing is installed here; each kit installs its trainer where it runs. " + here),
        install_hint=None,
        docs_url="https://github.com/ml-explore/mlx-lm",
        phase="Phase 7",
        details={"nvidia_gpu_detected": has_nvidia, "apple_silicon": apple_silicon},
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
        hf_datasets_status(),
        get_sdk_adapter().status(refresh=refresh),
        training_kits_status(),
    ]
    statuses.extend(_cached_planned(refresh))
    return statuses


_planned_cache: list[FrameworkStatus] | None = None


def _cached_planned(refresh: bool) -> list[FrameworkStatus]:
    global _planned_cache
    if refresh or _planned_cache is None:
        _planned_cache = [_planned_status(fw) for fw in PLANNED]
    return _planned_cache
