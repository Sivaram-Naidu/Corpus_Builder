"""Application settings, loaded from environment variables prefixed with CORPUSFORGE_."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CORPUSFORGE_",
        env_file=BACKEND_DIR / ".env",
        extra="ignore",
    )

    app_name: str = "CorpusForge"
    app_version: str = "0.1.0"
    log_level: str = "INFO"

    # Storage
    data_dir: Path = BACKEND_DIR / "data"
    database_url: str | None = None

    # Upload limits / safety
    max_file_bytes: int = 512 * 1024**2
    max_request_bytes: int = 2 * 1024**3
    max_files_per_upload: int = 100
    max_zip_uncompressed_bytes: int = 2 * 1024**3
    max_zip_compression_ratio: int = 200
    max_json_file_bytes: int = 256 * 1024**2

    # Isolated framework environments (see backend/scripts/setup_engine.py)
    engines_dir: Path = BACKEND_DIR / "engines"
    docling_timeout_seconds: int = 3600  # whole Docling batch (per job)
    docling_num_threads: int = 4
    # When to suggest DataTrove (Phase 6) for a project: extracted text, document
    # count, or the last curation's duration. CORPUSFORGE_SCALE_SUGGEST_*.
    scale_suggest_chars: int = 2_000_000_000
    scale_suggest_documents: int = 500_000
    scale_suggest_curation_seconds: int = 3600
    # auto | cpu | mps | cuda (env CORPUSFORGE_DOCLING_DEVICE). auto uses the Apple GPU on an
    # Apple Silicon Mac; set cpu if a model misbehaves on MPS.
    docling_device: Literal["auto", "cpu", "mps", "cuda"] = "auto"
    # Models fetched by `scripts/setup_engine.py docling --prefetch-models`. Used when
    # present, so conversions run offline; otherwise Docling downloads on first use.
    docling_artifacts_path: Path = Path.home() / ".cache" / "docling" / "models"
    # IBM Data Prep Kit engine (Phase 2). Models live inside the engine folder and
    # are fetched by `scripts/setup_engine.py dpk --prefetch-models`.
    dpk_timeout_seconds: int = 3600  # whole curation run in the DPK worker
    sdk_timeout_seconds: int = 6 * 3600  # whole synthetic-generation run (local CPU models are slow)
    llm_api_key: str | None = None  # CORPUSFORGE_LLM_API_KEY: overrides the key saved in Settings
    llm_request_timeout_seconds: float = 300.0  # one model call

    # Background jobs
    worker_threads: int = 2
    sync_jobs: bool = False  # run jobs inline (tests / debugging)

    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]

    @property
    def resolved_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        return f"sqlite:///{(self.data_dir / 'corpusforge.db').as_posix()}"

    @property
    def storage_root(self) -> Path:
        return self.data_dir / "storage"

    @property
    def tmp_dir(self) -> Path:
        return self.data_dir / "tmp"

    @property
    def dpk_langid_model_path(self) -> Path:
        return self.engines_dir / "dpk" / "models" / "lid.176.ftz"

    @property
    def dpk_nltk_data_dir(self) -> Path:
        return self.engines_dir / "dpk" / "nltk_data"


@lru_cache
def get_settings() -> Settings:
    return Settings()
