"""Isolated Python environments for frameworks with heavy or conflicting
dependencies (Docling/PyTorch, IBM Data Prep Kit, ...).

Each engine lives in `<engines_dir>/<name>/.venv` (created by
`backend/scripts/setup_engine.py`). Work is executed by a standalone worker
script run with that environment's interpreter in isolated mode (`python -I`):

* request:  a JSON file passed as the only argument
* progress: one JSON object per line on stdout (`{"event": ...}`)
* logs:     stderr (kept as a tail for error messages)

Running heavy frameworks in a child process also means their memory (models,
PyTorch) is returned to the OS when a job finishes."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.integrations.base import IntegrationError

logger = logging.getLogger(__name__)

WORKERS_DIR = Path(__file__).resolve().parent / "workers"
STDERR_TAIL_LINES = 40

EventHandler = Callable[[dict[str, Any]], None]


class IsolatedEnvironment:
    def __init__(self, name: str) -> None:
        self.name = name
        self.root = get_settings().engines_dir / name / ".venv"

    @property
    def python(self) -> Path:
        if sys.platform == "win32":
            return self.root / "Scripts" / "python.exe"
        return self.root / "bin" / "python"

    def exists(self) -> bool:
        return self.python.is_file()

    def package_versions(self, packages: list[str], timeout: float = 60) -> dict[str, str | None]:
        """Installed versions inside the environment (None = not installed)."""
        code = (
            "import json,sys,importlib.metadata as m\n"
            "out={}\n"
            "for p in sys.argv[1:]:\n"
            "    try: out[p]=m.version(p)\n"
            "    except m.PackageNotFoundError: out[p]=None\n"
            "print(json.dumps(out))\n"
        )
        result = subprocess.run(
            [str(self.python), "-I", "-c", code, *packages],
            capture_output=True, text=True, timeout=timeout, **_no_window(),
        )
        if result.returncode != 0:
            raise IntegrationError(
                f"Could not inspect the '{self.name}' environment: {result.stderr.strip()[-500:]}"
            )
        return json.loads(result.stdout.strip().splitlines()[-1])

    def run_worker(
        self,
        script: str,
        request: dict[str, Any],
        *,
        on_event: EventHandler | None = None,
        timeout: float | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        """Run `workers/<script>` in this environment and collect its events."""
        if not self.exists():
            raise IntegrationError(f"Isolated environment '{self.name}' is not installed.")
        script_path = WORKERS_DIR / script
        settings = get_settings()
        settings.tmp_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w", suffix=".json", dir=settings.tmp_dir, delete=False, encoding="utf-8"
        ) as fh:
            json.dump(request, fh)
            request_path = Path(fh.name)

        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", **(extra_env or {})}
        events: list[dict[str, Any]] = []
        stderr_tail: deque[str] = deque(maxlen=STDERR_TAIL_LINES)
        logger.info("Starting %s worker %s", self.name, script)
        try:
            proc = subprocess.Popen(
                [str(self.python), "-I", str(script_path), str(request_path)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                encoding="utf-8", errors="replace", env=env, **_no_window(),
            )

            def drain_stderr() -> None:
                assert proc.stderr is not None
                for line in proc.stderr:
                    stderr_tail.append(line.rstrip())
                    logger.debug("[%s] %s", self.name, line.rstrip())

            stderr_thread = threading.Thread(target=drain_stderr, daemon=True)
            stderr_thread.start()

            timer: threading.Timer | None = None
            if timeout:
                timer = threading.Timer(timeout, proc.kill)
                timer.start()
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    line = line.strip()
                    if not line.startswith("{"):
                        continue  # stray library output
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    events.append(event)
                    if on_event is not None:
                        on_event(event)
                returncode = proc.wait()
            except BaseException:
                # The caller's event handler (or anything else) failed: never leave the
                # heavy worker running unsupervised, without its time limit.
                proc.kill()
                proc.wait()
                raise
            finally:
                if timer is not None:
                    timer.cancel()
                if proc.stdout is not None:
                    proc.stdout.close()
            stderr_thread.join(timeout=5)
        finally:
            request_path.unlink(missing_ok=True)

        if returncode != 0:
            tail = "\n".join(list(stderr_tail)[-8:]).strip()
            if timeout and returncode in (-9, 1) and not any(e.get("event") == "finished" for e in events):
                hint = f" (the worker may have exceeded the {timeout:.0f}s time limit or run out of memory)"
            else:
                hint = ""
            raise IntegrationError(
                f"{self.name} worker exited with code {returncode}{hint}."
                + (f" Last output: {tail[-800:]}" if tail else "")
            )
        return events


def _no_window() -> dict[str, Any]:
    """Avoid flashing console windows when spawning on Windows."""
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NO_WINDOW}  # type: ignore[attr-defined]
    return {}
