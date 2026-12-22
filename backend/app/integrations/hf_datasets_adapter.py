"""Hugging Face Datasets (Phase 3): runs in the API process.

It is pure Python on top of pyarrow and has no conflicts with the API
environment, so unlike Docling and IBM Data Prep Kit it needs no isolated
environment. It formats, validates (typed Arrow schemas) and writes datasets."""

from __future__ import annotations

import importlib.metadata

from app.integrations.base import FrameworkStatus

STAGES = ["transformation", "dataset_validation", "export"]


def hf_datasets_status() -> FrameworkStatus:
    try:
        version = importlib.metadata.version("datasets")
    except importlib.metadata.PackageNotFoundError:
        version = None
    return FrameworkStatus(
        name="hf_datasets",
        display_name="Hugging Face Datasets",
        available=version is not None,
        integrated=True,
        mode="in-process" if version else "not-installed",
        version=version,
        stages=STAGES,
        message=(
            "Formats curated documents for CPT or SFT, enforces each format's schema, splits by source "
            "document and writes JSONL/Parquet exports for MLX LM, TRL/Unsloth or managed fine-tuning APIs."
            if version else "Not installed: dataset building is unavailable."
        ),
        install_hint="pip install -r requirements.txt",
        docs_url="https://huggingface.co/docs/datasets",
        phase="Phase 3",
        details={"pyarrow": _version("pyarrow")},
    )


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None
