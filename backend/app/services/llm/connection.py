"""Saved model connection, plus checks against the endpoint.

Both modes speak the OpenAI chat-completions API: a cloud provider (default)
or a local server such as Ollama or LM Studio. The key never leaves the
backend except in the Authorization header to the configured API."""

from __future__ import annotations

import time
from dataclasses import dataclass

import httpx
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.exceptions import ValidationFailed
from app.models import LlmSetting
from app.schemas.llm import (
    API_PRESETS, LOCAL_DEFAULTS, LlmSettingsOut, LlmSettingsUpdate, LlmTestResult, LocalModelsOut, is_local_url,
)


@dataclass(frozen=True)
class Connection:
    mode: str
    base_url: str
    model: str
    api_key: str | None

    @property
    def label(self) -> str:
        return f"{self.model} ({'local' if self.mode == 'local' else 'API'})"


def get_llm_setting(db: Session) -> LlmSetting:
    row = db.get(LlmSetting, "default")
    if row is None:
        preset = API_PRESETS["openai"]
        row = LlmSetting(id="default", mode="api", api_provider="openai", api_base_url=preset["base_url"],
                         api_model=preset["model"], local_base_url=LOCAL_DEFAULTS["base_url"],
                         local_model=LOCAL_DEFAULTS["model"])
        db.add(row)
        db.commit()
    return row


def _effective_key(row: LlmSetting) -> tuple[str | None, bool]:
    env_key = get_settings().llm_api_key
    return (env_key, True) if env_key else (row.api_key or None, False)


def resolve_connection(row: LlmSetting, mode: str | None = None) -> Connection:
    mode = mode or row.mode
    if mode == "local":
        return Connection("local", row.local_base_url, row.local_model, None)
    key, _ = _effective_key(row)
    return Connection("api", row.api_base_url, row.api_model, key)


def missing_for(conn: Connection) -> str | None:
    """Why this connection can't be used yet (None when it can)."""
    if not conn.base_url:
        return "Set the API URL in Settings → Language model." if conn.mode == "api" else "Set the local server URL."
    if not conn.model:
        return "Choose a model in Settings → Language model."
    if conn.mode == "api" and not conn.api_key and not is_local_url(conn.base_url):
        return "Add an API key in Settings → Language model (or switch to the local model)."
    return None


def settings_out(row: LlmSetting) -> LlmSettingsOut:
    key, from_env = _effective_key(row)
    return LlmSettingsOut(
        mode=row.mode, api_provider=row.api_provider, api_base_url=row.api_base_url, api_model=row.api_model,
        has_api_key=bool(key), api_key_hint=key[-4:] if key and len(key) >= 8 else None,
        api_key_from_env=from_env, local_base_url=row.local_base_url, local_model=row.local_model,
        updated_at=row.updated_at, configured=missing_for(resolve_connection(row)) is None,
    )


def update_settings(db: Session, update: LlmSettingsUpdate) -> LlmSetting:
    row = get_llm_setting(db)
    data = update.model_dump(exclude_unset=True)
    if "api_provider" in data and data["api_provider"] != row.api_provider:
        preset = API_PRESETS[data["api_provider"]]
        # A new provider gets its own URL and model unless the request sets them,
        # and never inherits the previous provider's key.
        data.setdefault("api_base_url", preset["base_url"])
        data.setdefault("api_model", preset["model"])
        data.setdefault("api_key", "")
    for name, value in data.items():
        if name == "api_key":
            row.api_key = value or None
        elif value is not None:
            setattr(row, name, value)
    db.commit()
    db.refresh(row)
    return row


def _headers(conn: Connection) -> dict[str, str]:
    return {"Authorization": f"Bearer {conn.api_key}"} if conn.api_key else {}


def _describe_http_error(response: httpx.Response, conn: Connection) -> str:
    try:
        body = response.json()
        detail = body.get("error", body)
        detail = detail.get("message", detail) if isinstance(detail, dict) else detail
    except ValueError:
        detail = response.text
    detail = str(detail).strip()[:300]
    hints = {401: "The API key was rejected.", 403: "The API key is not allowed to use this model.",
             404: f"Model '{conn.model}' or the URL was not found.", 429: "Rate limit or quota reached."}
    return f"{hints.get(response.status_code, f'HTTP {response.status_code}.')} {detail}".strip()


def test_connection(conn: Connection) -> LlmTestResult:
    base = dict(mode=conn.mode, model=conn.model, base_url=conn.base_url)
    problem = missing_for(conn)
    if problem:
        return LlmTestResult(ok=False, error=problem, **base)
    started = time.perf_counter()
    try:
        response = httpx.post(
            f"{conn.base_url}/chat/completions", headers=_headers(conn), timeout=120.0,
            json={"model": conn.model, "temperature": 0, "max_tokens": 8,
                  "messages": [{"role": "user", "content": "Reply with the single word: ready"}]},
        )
    except httpx.HTTPError as exc:
        hint = " Is Ollama running?" if conn.mode == "local" else ""
        return LlmTestResult(ok=False, error=f"Could not reach {conn.base_url}: {type(exc).__name__}.{hint}", **base)
    seconds = round(time.perf_counter() - started, 2)
    if response.status_code != 200:
        return LlmTestResult(ok=False, seconds=seconds, error=_describe_http_error(response, conn), **base)
    try:
        reply = response.json()["choices"][0]["message"]["content"] or ""
    except (ValueError, KeyError, IndexError, TypeError):
        return LlmTestResult(ok=False, seconds=seconds, error="The server answered, but not in the OpenAI "
                             "chat-completions format.", **base)
    return LlmTestResult(ok=True, seconds=seconds, reply=reply.strip()[:200], **base)


def list_local_models(row: LlmSetting) -> LocalModelsOut:
    url = row.local_base_url
    try:
        response = httpx.get(f"{url}/models", timeout=10.0)
        response.raise_for_status()
        models = sorted(str(m.get("id")) for m in response.json().get("data", []) if m.get("id"))
        return LocalModelsOut(reachable=True, base_url=url, models=models)
    except (httpx.HTTPError, ValueError, AttributeError) as exc:
        return LocalModelsOut(reachable=False, base_url=url, error=f"{type(exc).__name__}: {str(exc)[:200]}")


def require_connection(db: Session, mode: str | None) -> Connection:
    conn = resolve_connection(get_llm_setting(db), mode)
    problem = missing_for(conn)
    if problem:
        raise ValidationFailed(problem)
    return conn
