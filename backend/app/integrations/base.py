"""Common interface for external framework integrations.

Every framework (Docling, IBM Data Prep Kit, Hugging Face Datasets, ...) is
wrapped by an adapter that reports availability/version in a standard shape
and exposes only operations it has actually implemented. The rest of the app
talks to adapters, never to framework internals, so engines can be swapped and
no framework's native output format leaks into the application."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, ClassVar, Literal

from app.core.exceptions import CorpusForgeError

ExecutionMode = Literal["in-process", "isolated-env", "not-installed", "generated-kit"]


class IntegrationError(CorpusForgeError):
    """A framework is unavailable or one of its operations failed."""

    status_code = 503


@dataclass
class FrameworkStatus:
    name: str
    display_name: str
    available: bool
    integrated: bool
    mode: ExecutionMode
    version: str | None = None
    stages: list[str] = field(default_factory=list)
    message: str | None = None
    install_hint: str | None = None
    docs_url: str | None = None
    phase: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class FrameworkAdapter(ABC):
    name: ClassVar[str]
    display_name: ClassVar[str]
    docs_url: ClassVar[str]
    stages: ClassVar[tuple[str, ...]]
    status_ttl_seconds: ClassVar[float] = 60.0

    def __init__(self) -> None:
        self._status: FrameworkStatus | None = None
        self._status_at = 0.0

    def status(self, refresh: bool = False) -> FrameworkStatus:
        """Cached availability check (probing an isolated env spawns a process)."""
        now = time.monotonic()
        if refresh or self._status is None or now - self._status_at > self.status_ttl_seconds:
            self._status = self._probe()
            self._status_at = now
        return self._status

    def require(self) -> FrameworkStatus:
        status = self.status()
        if not status.available:
            raise IntegrationError(
                f"{self.display_name} is not available: {status.message or 'not installed'}"
                + (f" Install with: {status.install_hint}" if status.install_hint else "")
            )
        return status

    @abstractmethod
    def _probe(self) -> FrameworkStatus:
        """Check installation, version and configuration."""
