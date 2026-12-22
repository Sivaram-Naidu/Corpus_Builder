"""Extractor interface. Extractors are generators of ExtractedUnit so that large
files are written out incrementally instead of being held in memory."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from app.schemas.pipeline import ExtractionOptions

logger = logging.getLogger(__name__)

MAX_WARNINGS = 50


@dataclass
class ExtractedUnit:
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    title: str | None = None


class BaseExtractor(ABC):
    name: ClassVar[str]
    version: ClassVar[str] = "1.0.0"
    formats: ClassVar[tuple[str, ...]]

    def __init__(self, options: ExtractionOptions) -> None:
        self.options = options
        self.warnings: list[str] = []

    @abstractmethod
    def extract(self, path: Path) -> Iterator[ExtractedUnit]:
        """Yield extracted units. Raise ExtractionError for unrecoverable problems."""

    def warn(self, message: str) -> None:
        logger.warning("[%s] %s", self.name, message)
        if len(self.warnings) < MAX_WARNINGS and message not in self.warnings:
            self.warnings.append(message)
