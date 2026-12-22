"""CorpusForge API entry point.

Run:  uvicorn app.main:app --reload   (from the backend/ directory)
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.router import api_router
from app.core.config import get_settings
from app.core.exceptions import CorpusForgeError
from app.core.logging import configure_logging
from app.database.session import init_db
from app.services.pipeline.runner import recover_interrupted_jobs
from app.utils.filenames import format_bytes
from app.workers.job_queue import get_job_queue

logger = logging.getLogger("corpusforge")


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level)
    for directory in (settings.data_dir, settings.storage_root, settings.tmp_dir):
        directory.mkdir(parents=True, exist_ok=True)
    init_db()
    recover_interrupted_jobs()
    logger.info("%s %s started; data dir: %s", settings.app_name, settings.app_version, settings.data_dir)
    yield
    get_job_queue().shutdown()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Automated LLM corpus builder and dataset preparation platform.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def limit_request_size(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > settings.max_request_bytes:
            return JSONResponse(
                status_code=413,
                content={"detail": f"Request exceeds {format_bytes(settings.max_request_bytes)}."},
            )
        return await call_next(request)

    @app.exception_handler(CorpusForgeError)
    async def handle_domain_error(_request: Request, exc: CorpusForgeError) -> JSONResponse:
        if exc.status_code >= 500:
            logger.error("Server error: %s", exc.message)
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})

    app.include_router(api_router)
    return app


app = create_app()
