"""Engine / session management. SQLite runs in WAL mode so the API can read
while background jobs write."""

from __future__ import annotations

import logging

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings

_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None


def get_engine() -> Engine:
    global _engine, _session_factory
    if _engine is None:
        settings = get_settings()
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        url = settings.resolved_database_url
        is_sqlite = url.startswith("sqlite")
        connect_args: dict[str, Any] = (
            {"check_same_thread": False, "timeout": 30} if is_sqlite else {}
        )
        engine = create_engine(url, connect_args=connect_args)
        if is_sqlite:

            @event.listens_for(engine, "connect")
            def _sqlite_pragmas(dbapi_conn: Any, _record: Any) -> None:
                cur = dbapi_conn.cursor()
                cur.execute("PRAGMA journal_mode=WAL")
                cur.execute("PRAGMA foreign_keys=ON")
                cur.execute("PRAGMA busy_timeout=30000")
                cur.close()

        _engine = engine
        _session_factory = sessionmaker(bind=engine, expire_on_commit=False, autoflush=False)
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    get_engine()
    assert _session_factory is not None
    return _session_factory


@contextmanager
def session_scope() -> Iterator[Session]:
    session = get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_db() -> Iterator[Session]:
    """FastAPI dependency."""
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()


def init_db() -> None:
    from app.models import Base

    engine = get_engine()
    Base.metadata.create_all(engine)
    # At most one queued/running job per project, enforced by the database so two
    # simultaneous requests can't both start one. (Added after the first release:
    # created here, not in the model, so existing databases get it too.)
    try:
        with engine.begin() as conn:
            conn.exec_driver_sql(
                "CREATE UNIQUE INDEX IF NOT EXISTS uq_jobs_one_active_per_project "
                "ON jobs(project_id) WHERE status IN ('queued', 'running')"
            )
    except Exception:  # pragma: no cover - only if an old crash left two active jobs
        logging.getLogger(__name__).warning(
            "Could not create the one-active-job-per-project index; the application check still applies.",
            exc_info=True,
        )
