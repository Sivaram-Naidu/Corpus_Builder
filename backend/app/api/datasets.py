from __future__ import annotations

from fastapi import APIRouter, Depends, Response, status
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_project_or_404, jobs_out
from app.core.exceptions import NotFoundError, StorageError
from app.database.session import get_db
from app.models import DatasetExport
from app.schemas.dataset import FORMAT_LABELS, TARGET_LABELS, DatasetRequest
from app.schemas.dataset_out import DatasetDetail, DatasetOut
from app.schemas.job import JobOut
from app.services.datasets.building import SPLIT_FILES
from app.services.datasets.formatting import SKIP_LABELS
from app.services.datasets.runner import create_dataset_job, delete_dataset_files
from app.services.storage import get_storage

router = APIRouter(tags=["datasets"])


def dataset_out(ds: DatasetExport) -> DatasetOut:
    report = ds.report or {}
    names = SPLIT_FILES.get(ds.target, {})
    return DatasetOut(
        id=ds.id, project_id=ds.project_id, job_id=ds.job_id, name=ds.name,
        format=ds.format, format_label=FORMAT_LABELS.get(ds.format, ds.format),
        target=ds.target, target_label=TARGET_LABELS.get(ds.target, ds.target),
        source=ds.source, row_count=ds.row_count, splits=ds.splits,
        split_files={s: names.get(s, s) for s, stats in ds.splits.items() if stats.get("rows")},
        warnings=report.get("warnings", []), skipped=report.get("skipped", {}),
        skipped_labels={k: SKIP_LABELS.get(k, k) for k in report.get("skipped", {})},
        detected_fields=report.get("detected_fields", {}), files=report.get("files", []),
        created_at=ds.created_at, download_url=f"/api/datasets/{ds.id}/download",
        held_out_documents=len((report.get("held_out") or {}).get("document_ids", [])),
        held_out_pairs=len((report.get("held_out") or {}).get("pair_ids", [])),
        held_out_skipped=report.get("held_out_skipped", 0),
    )


def _get_dataset(db: Session, dataset_id: str) -> DatasetExport:
    ds = db.get(DatasetExport, dataset_id)
    if ds is None:
        raise NotFoundError(f"Dataset {dataset_id} not found.")
    return ds


@router.post("/projects/{project_id}/datasets", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
def build_dataset(project_id: str, request: DatasetRequest | None = None, db: Session = Depends(get_db)) -> JobOut:
    """Start a dataset build job (transformation -> validation -> export)."""
    project = get_project_or_404(db, project_id)
    job = create_dataset_job(db, project, request or DatasetRequest())
    db.refresh(job)
    return jobs_out(db, [job])[0]


@router.get("/projects/{project_id}/datasets", response_model=list[DatasetOut])
def list_datasets(project_id: str, db: Session = Depends(get_db)) -> list[DatasetOut]:
    get_project_or_404(db, project_id)
    rows = db.scalars(select(DatasetExport).where(DatasetExport.project_id == project_id)
                      .order_by(DatasetExport.created_at.desc()))
    return [dataset_out(ds) for ds in rows]


@router.get("/datasets/{dataset_id}", response_model=DatasetDetail)
def get_dataset(dataset_id: str, db: Session = Depends(get_db)) -> DatasetDetail:
    ds = _get_dataset(db, dataset_id)
    readme: str | None
    try:
        with get_storage().open_read(ds.storage_prefix + "README.md") as fh:
            readme = fh.read().decode("utf-8")
    except (StorageError, OSError):
        readme = None
    return DatasetDetail(
        **dataset_out(ds).model_dump(), config=DatasetRequest.model_validate(ds.config),
        config_hash=ds.config_hash, samples=ds.samples, readme=readme,
    )


@router.get("/datasets/{dataset_id}/download")
def download_dataset(dataset_id: str, db: Session = Depends(get_db)) -> FileResponse:
    ds = _get_dataset(db, dataset_id)
    storage = get_storage()
    with storage.local_path(ds.storage_prefix + "export.zip") as path:
        return FileResponse(path, media_type="application/zip",
                            filename=(ds.report or {}).get("zip_name", "dataset.zip"))


@router.delete("/datasets/{dataset_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_dataset(dataset_id: str, db: Session = Depends(get_db)) -> Response:
    ds = _get_dataset(db, dataset_id)
    delete_dataset_files(get_storage(), ds)
    db.delete(ds)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
