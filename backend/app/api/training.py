"""Training hand-off (Phase 7): presets, a plan preview and the kit download."""

from __future__ import annotations

import shutil
import uuid

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session
from starlette.background import BackgroundTask

from app.core.config import get_settings
from app.core.exceptions import NotFoundError
from app.database.session import get_db
from app.models import DatasetExport
from app.schemas.training import TrainingKitRequest, TrainingPlan, TrainingPresets
from app.services.storage import get_storage
from app.services.training.kit import build_kit, plan, to_plan_out
from app.services.training.presets import MEMORY_OPTIONS, MLX_MODELS, UNSLOTH_MODELS

router = APIRouter(tags=["training"])


def _dataset(db: Session, dataset_id: str) -> DatasetExport:
    ds = db.get(DatasetExport, dataset_id)
    if ds is None:
        raise NotFoundError(f"Dataset {dataset_id} not found.")
    return ds


@router.get("/training/presets", response_model=TrainingPresets)
def training_presets() -> TrainingPresets:
    return TrainingPresets(mlx=MLX_MODELS, unsloth=UNSLOTH_MODELS, memory_options=MEMORY_OPTIONS)


@router.post("/datasets/{dataset_id}/training-plan", response_model=TrainingPlan)
def training_plan(dataset_id: str, request: TrainingKitRequest, db: Session = Depends(get_db)) -> TrainingPlan:
    """The settings, files, commands and warnings a kit would have, without building it."""
    ds = _dataset(db, dataset_id)
    return to_plan_out(plan(db, ds, request), ds, request)


@router.post("/datasets/{dataset_id}/training-kit")
def training_kit(dataset_id: str, request: TrainingKitRequest, db: Session = Depends(get_db)) -> FileResponse:
    """Download the kit: dataset + trainer config + scripts + README, as a zip."""
    ds = _dataset(db, dataset_id)
    work = get_settings().tmp_dir / f"trainkit-{uuid.uuid4().hex}"
    work.mkdir(parents=True)
    try:
        zip_path, name = build_kit(db, get_storage(), ds, request, work)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return FileResponse(zip_path, media_type="application/zip", filename=name,
                        background=BackgroundTask(shutil.rmtree, work, ignore_errors=True))
