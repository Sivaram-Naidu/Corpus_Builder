"""Language-model connection settings (Phase 4: synthetic data generation)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator

LlmMode = Literal["api", "local"]
ApiProvider = Literal["openai", "groq", "openrouter", "together", "custom"]

# Defaults only: every field stays editable, since providers rename models often.
API_PRESETS: dict[str, dict[str, str]] = {
    "openai": {"label": "OpenAI", "base_url": "https://api.openai.com/v1", "model": "gpt-4o-mini"},
    "groq": {"label": "Groq", "base_url": "https://api.groq.com/openai/v1", "model": "llama-3.3-70b-versatile"},
    "openrouter": {"label": "OpenRouter", "base_url": "https://openrouter.ai/api/v1",
                   "model": "meta-llama/llama-3.3-70b-instruct"},
    "together": {"label": "Together AI", "base_url": "https://api.together.xyz/v1",
                 "model": "meta-llama/Llama-3.3-70B-Instruct-Turbo"},
    "custom": {"label": "Other OpenAI-compatible API", "base_url": "", "model": ""},
}
LOCAL_DEFAULTS = {"base_url": "http://127.0.0.1:11434/v1", "model": "qwen2.5:3b"}
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "[::1]"}


def is_local_url(url: str) -> bool:
    return (urlparse(url).hostname or "").lower() in _LOCAL_HOSTS


def check_base_url(url: str, *, require_https_for_remote: bool) -> str:
    url = url.strip().rstrip("/")
    if not url:
        return url
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Enter a full URL such as https://api.openai.com/v1")
    if parsed.username or parsed.password:
        raise ValueError("Don't put credentials in the URL; use the API key field.")
    if require_https_for_remote and parsed.scheme != "https" and not is_local_url(url):
        raise ValueError("Use https for a remote API, so the key is never sent unencrypted.")
    return url


class LlmSettingsOut(BaseModel):
    mode: LlmMode
    api_provider: ApiProvider
    api_base_url: str
    api_model: str
    has_api_key: bool
    api_key_hint: str | None = Field(None, description="Last 4 characters of the saved key")
    api_key_from_env: bool = False
    local_base_url: str
    local_model: str
    updated_at: datetime | None = None
    presets: dict[str, dict[str, str]] = API_PRESETS
    local_defaults: dict[str, str] = LOCAL_DEFAULTS
    configured: bool = Field(description="The selected mode has everything it needs to make a call")


class LlmSettingsUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: LlmMode | None = None
    api_provider: ApiProvider | None = None
    api_base_url: str | None = Field(None, max_length=500)
    api_model: str | None = Field(None, max_length=200)
    api_key: str | None = Field(None, max_length=500, description="Omit to keep the saved key; empty string clears it")
    local_base_url: str | None = Field(None, max_length=500)
    local_model: str | None = Field(None, max_length=200)

    @field_validator("api_base_url")
    @classmethod
    def _api_url(cls, value: str | None) -> str | None:
        return None if value is None else check_base_url(value, require_https_for_remote=True)

    @field_validator("local_base_url")
    @classmethod
    def _local_url(cls, value: str | None) -> str | None:
        return None if value is None else check_base_url(value, require_https_for_remote=False)

    @field_validator("api_model", "local_model", "api_key")
    @classmethod
    def _strip(cls, value: str | None) -> str | None:
        return None if value is None else value.strip()


class LlmTestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: LlmMode | None = None  # default: the saved mode


class LlmTestResult(BaseModel):
    ok: bool
    mode: LlmMode
    model: str
    base_url: str
    seconds: float | None = None
    reply: str | None = None
    error: str | None = None


class LocalModelsOut(BaseModel):
    reachable: bool
    base_url: str
    models: list[str] = []
    error: str | None = None
