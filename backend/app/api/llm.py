from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.schemas.llm import LlmSettingsOut, LlmSettingsUpdate, LlmTestRequest, LlmTestResult, LocalModelsOut
from app.services.llm.connection import (
    get_llm_setting, list_local_models, resolve_connection, settings_out, test_connection, update_settings,
)

router = APIRouter(prefix="/settings/llm", tags=["settings"])


@router.get("", response_model=LlmSettingsOut)
def read_llm_settings(db: Session = Depends(get_db)) -> LlmSettingsOut:
    """The model connection for synthetic data. The API key is never returned."""
    return settings_out(get_llm_setting(db))


@router.put("", response_model=LlmSettingsOut)
def write_llm_settings(update: LlmSettingsUpdate, db: Session = Depends(get_db)) -> LlmSettingsOut:
    return settings_out(update_settings(db, update))


@router.post("/test", response_model=LlmTestResult)
async def test_llm(request: LlmTestRequest | None = None, db: Session = Depends(get_db)) -> LlmTestResult:
    """Send one tiny chat request to the saved API or local model."""
    conn = resolve_connection(get_llm_setting(db), request.mode if request else None)
    return await run_in_threadpool(test_connection, conn)


@router.get("/local-models", response_model=LocalModelsOut)
async def local_models(db: Session = Depends(get_db)) -> LocalModelsOut:
    """Models the local server (e.g. Ollama) has downloaded."""
    return await run_in_threadpool(list_local_models, get_llm_setting(db))
