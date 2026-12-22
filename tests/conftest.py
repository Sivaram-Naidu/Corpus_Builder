"""Test configuration: isolate all data in a temp dir and run jobs inline.
Environment must be set before any `app` module is imported."""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

_DATA_DIR = Path(tempfile.mkdtemp(prefix="corpusforge-test-"))
os.environ["CORPUSFORGE_DATA_DIR"] = str(_DATA_DIR)
os.environ["CORPUSFORGE_SYNC_JOBS"] = "true"
# Real isolated engines (e.g. backend/engines/docling) are only used by the
# opt-in integration tests; the default suite exercises the native fallback.
REAL_ENGINES_DIR = Path(__file__).resolve().parents[1] / "backend" / "engines"
os.environ["CORPUSFORGE_ENGINES_DIR"] = str(_DATA_DIR / "no-engines")
os.environ["CORPUSFORGE_LOG_LEVEL"] = "WARNING"

import pytest  # noqa: E402

from tests import samples  # noqa: E402


@pytest.fixture(scope="session")
def client() -> Iterator[object]:
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def sample_dir(tmp_path: Path) -> Path:
    return samples.build_all(tmp_path)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    from app.database import session as db_session

    if db_session._engine is not None:
        db_session._engine.dispose()

    def _on_error(func, path, _exc):  # raw files are read-only by design
        try:
            os.chmod(path, 0o666)
            func(path)
        except OSError:
            pass

    shutil.rmtree(_DATA_DIR, onexc=_on_error)
