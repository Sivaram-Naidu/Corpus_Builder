"""Background job execution.

Jobs are persisted in SQLite (status, stages, config), so the executor only
needs to call `task(job_id)`. The default is an in-process thread pool, which
needs no extra infrastructure and works on Windows. A Celery/RQ implementation
can be added behind the same JobQueue interface for multi-node deployments."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from functools import lru_cache

from app.core.config import get_settings

logger = logging.getLogger(__name__)

Task = Callable[[str], None]


class JobQueue(ABC):
    @abstractmethod
    def submit(self, task: Task, job_id: str) -> None: ...

    def shutdown(self) -> None:  # pragma: no cover - trivial
        pass


class ThreadPoolJobQueue(JobQueue):
    def __init__(self, workers: int) -> None:
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="corpusforge-job")

    def submit(self, task: Task, job_id: str) -> None:
        future = self._executor.submit(task, job_id)

        def _log_failure(fut: Future[None]) -> None:
            if (exc := fut.exception()) is not None:
                logger.error("Job %s crashed outside its own error handling: %s", job_id, exc)

        future.add_done_callback(_log_failure)

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)


class InlineJobQueue(JobQueue):
    """Runs jobs synchronously; used by tests and for debugging."""

    def submit(self, task: Task, job_id: str) -> None:
        task(job_id)


@lru_cache
def get_job_queue() -> JobQueue:
    settings = get_settings()
    if settings.sync_jobs:
        return InlineJobQueue()
    return ThreadPoolJobQueue(settings.worker_threads)
