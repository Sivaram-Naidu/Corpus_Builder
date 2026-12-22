"""Phase 4: model connection settings, Synthetic Data Kit generation with an LLM
judge, the review queue, and approved pairs in dataset builds.

Generation runs the real kit in its isolated environment (skipped when it isn't
installed) against a small fake OpenAI-compatible server, so the tests need no
model and no network."""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from app.core.config import get_settings
from app.integrations import sdk_adapter as sdk_mod
from tests.conftest import REAL_ENGINES_DIR

REAL_SDK = (REAL_ENGINES_DIR / "sdk" / ".venv").exists()
_skip_without_sdk = pytest.mark.skipif(not REAL_SDK, reason="Synthetic Data Kit engine not installed")


def sdk_only(fn: Any) -> Any:
    return pytest.mark.sdk(_skip_without_sdk(fn))

DOC_S3 = """Amazon S3 stores data as objects inside buckets. Each object has a key and can be up to 5 TB.

S3 Standard is for frequently accessed data. S3 Glacier Deep Archive is the cheapest class, for archives."""
DOC_IAM = """AWS IAM controls who can access which AWS resources. Policies are JSON documents.

An IAM role has temporary credentials and can be assumed by users, applications or AWS services."""


class FakeModel:
    """Answers the kit's prompts like a well-behaved model. Questions containing
    "weak" get a judge score of 3; every other pair gets 9."""

    def __init__(self) -> None:
        self.auth_headers: list[str | None] = []
        self.prompts: list[str] = []
        self.fail_all = False

    def reply(self, prompt: str) -> str:
        if "Reply with the single word" in prompt:
            return "ready"
        if "Rate each question-answer pair" in prompt:
            pairs = json.loads(prompt[prompt.index("QA pairs to rate:") + len("QA pairs to rate:"):].strip())
            return json.dumps([{**p, "rating": 3 if "weak" in p["question"] else 9} for p in pairs])
        topic = "S3" if "S3" in prompt else "IAM"
        if "reasoning examples" in prompt:
            return json.dumps([{"question": f"Why would you pick {topic}?",
                                "reasoning": f"Step 1: The text describes {topic}.\nStep 2: It explains its use.",
                                "answer": f"Because {topic} fits the need."}])
        return ("Here you go:\n" + json.dumps([
            {"question": f"What is {topic}?", "answer": f"{topic} is an AWS service."},
            {"question": f"A weak question about {topic}?", "answer": "Something."},
            {"question": f"What is {topic}?", "answer": "A repeated question."},
            {"question": "", "answer": "No question."},
        ]))


@pytest.fixture
def fake_model() -> Iterator[tuple[str, FakeModel]]:
    model = FakeModel()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

        def _send(self, code: int, body: dict[str, Any]) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path.endswith("/models"):
                self._send(200, {"object": "list", "data": [{"id": "fake-3b"}, {"id": "fake-8b"}]})
            else:
                self._send(404, {"error": {"message": "not found"}})

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            model.auth_headers.append(self.headers.get("Authorization"))
            if model.fail_all:
                self._send(401, {"error": {"message": "Invalid API key"}})
                return
            prompt = "\n".join(m["content"] for m in body["messages"])
            model.prompts.append(prompt)
            self._send(200, {"id": "x", "object": "chat.completion", "model": body["model"], "created": 0,
                             "choices": [{"index": 0, "finish_reason": "stop",
                                          "message": {"role": "assistant", "content": model.reply(prompt)}}],
                             "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1", model
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def real_sdk(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(get_settings(), "engines_dir", REAL_ENGINES_DIR)
    sdk_mod.get_sdk_adapter.cache_clear()
    yield
    sdk_mod.get_sdk_adapter.cache_clear()


@pytest.fixture(autouse=True)
def reset_llm_settings(client: Any) -> Iterator[None]:
    yield
    client.put("/api/settings/llm", json={"mode": "api", "api_provider": "openai"})


def _project(client: Any, files: dict[str, str], curate: bool = True) -> str:
    pid = client.post("/api/projects", json={"name": "Synthetic", "training_objective": "sft"}).json()["id"]
    upload = client.post(f"/api/projects/{pid}/upload",
                         files=[("files", (n, body.encode(), "text/plain")) for n, body in files.items()]).json()
    assert len(upload["accepted"]) == len(files), upload
    assert client.post(f"/api/projects/{pid}/process", json={}).json()["status"] == "completed"
    if curate:
        assert client.post(f"/api/projects/{pid}/curate", json={"engine": "native"}).json()["status"] == "completed"
    return pid


def _use_local(client: Any, url: str, model: str = "fake-3b") -> None:
    res = client.put("/api/settings/llm", json={"mode": "local", "local_base_url": url, "local_model": model})
    assert res.status_code == 200, res.text


# --------------------------------------------------------------------------- #
# Settings (no engine needed)

def test_settings_default_to_the_api_and_never_return_the_key(client: Any) -> None:
    s = client.get("/api/settings/llm").json()
    assert s["mode"] == "api" and s["api_provider"] == "openai"
    assert s["api_base_url"] == "https://api.openai.com/v1" and s["configured"] is False  # no key yet

    s = client.put("/api/settings/llm", json={"api_key": "sk-test-1234567890abcd"}).json()
    assert s["has_api_key"] and s["api_key_hint"] == "abcd" and s["configured"]
    assert "sk-test" not in json.dumps(client.get("/api/settings/llm").json())

    s = client.put("/api/settings/llm", json={"api_model": "gpt-4.1-mini"}).json()
    assert s["has_api_key"], "updating another field keeps the key"
    s = client.put("/api/settings/llm", json={"api_provider": "groq"}).json()
    assert s["api_base_url"] == "https://api.groq.com/openai/v1" and s["api_model"] == "llama-3.3-70b-versatile"
    assert not s["has_api_key"], "a key is never carried over to another provider"


def test_settings_reject_unsafe_urls(client: Any) -> None:
    assert client.put("/api/settings/llm", json={"api_base_url": "http://api.example.com/v1"}).status_code == 422
    assert client.put("/api/settings/llm", json={"api_base_url": "https://user:pw@api.example.com/v1"}).status_code == 422
    assert client.put("/api/settings/llm", json={"api_base_url": "ftp://x"}).status_code == 422
    assert client.put("/api/settings/llm", json={"local_base_url": "http://127.0.0.1:11434/v1"}).status_code == 200


def test_connection_test_and_local_model_list(client: Any, fake_model: tuple[str, FakeModel]) -> None:
    url, model = fake_model
    _use_local(client, url)
    result = client.post("/api/settings/llm/test", json={}).json()
    assert result["ok"] and result["reply"] == "ready" and result["mode"] == "local"
    assert client.get("/api/settings/llm/local-models").json()["models"] == ["fake-3b", "fake-8b"]

    model.fail_all = True
    result = client.post("/api/settings/llm/test", json={}).json()
    assert not result["ok"] and "API key was rejected" in result["error"]

    result = client.post("/api/settings/llm/test", json={"mode": "api"}).json()
    assert not result["ok"] and "API key" in result["error"]  # API mode has no key yet


def test_generation_needs_a_configured_model(client: Any) -> None:
    pid = _project(client, {"s3.txt": DOC_S3})
    res = client.post(f"/api/projects/{pid}/synthetic", json={})
    # Without the engine: 503; with it: 422 because the default API has no key.
    assert res.status_code in (422, 503)
    if res.status_code == 422:
        assert "API key" in res.json()["detail"]


def test_dataset_request_rejects_synthetic_pairs_for_cpt(client: Any) -> None:
    pid = _project(client, {"s3.txt": DOC_S3})
    res = client.post(f"/api/projects/{pid}/datasets", json={"format": "cpt_text", "synthetic": "include"})
    assert res.status_code == 422
    res = client.post(f"/api/projects/{pid}/datasets", json={"format": "sft_messages", "synthetic": "only"})
    assert res.status_code == 422 and "No approved synthetic pairs" in res.json()["detail"]


# --------------------------------------------------------------------------- #
# Generation with the real kit against the fake model

@sdk_only
def test_generate_judge_review_and_build(client: Any, real_sdk: None, fake_model: tuple[str, FakeModel]) -> None:
    url, model = fake_model
    _use_local(client, url)
    pid = _project(client, {"s3.txt": DOC_S3, "iam.txt": DOC_IAM})

    job = client.post(f"/api/projects/{pid}/synthetic",
                      json={"pairs_per_document": 5, "min_document_chars": 50, "threshold": 7}).json()
    assert job["status"] == "completed", job["message"]
    assert job["job_type"] == "synthetic" and job["result"]["model"] == "fake-3b"
    stages = {s["name"]: s for s in job["stages"]}
    assert stages["synthetic_generation"]["stats"]["framework"] == "Meta Synthetic Data Kit"
    assert stages["synthetic_judging"]["stats"]["below_threshold"] == 2
    # The kit's prompt was sent with the count CorpusForge asked for.
    assert any("Create 5 question-answer pairs" in p for p in model.prompts)

    summary = client.get(f"/api/projects/{pid}/synthetic/summary").json()
    # Per document: one good pair, one weak pair; the repeat and the empty one are dropped.
    assert summary["total"] == 4 and summary["by_status"] == {"pending": 2, "approved": 0, "rejected": 2}
    assert summary["documents"] == 2 and summary["average_rating"] == 6.0

    rejected = client.get(f"/api/projects/{pid}/synthetic/pairs", params={"status": "rejected"}).json()["items"]
    assert all("weak" in p["question"] and p["review_note"].startswith("Judge rated 3") for p in rejected)
    pending = client.get(f"/api/projects/{pid}/synthetic/pairs", params={"status": "pending"}).json()["items"]
    assert {p["source_file"] for p in pending} == {"s3.txt", "iam.txt"}

    # Review: edit + approve one, bulk-approve by rating, restore a rejected one.
    first = pending[0]
    edited = client.patch(f"/api/synthetic/pairs/{first['id']}",
                          json={"answer": "Edited answer.", "status": "approved"}).json()
    assert edited["edited"] and edited["status"] == "approved" and edited["reviewed_at"]
    bulk = client.post(f"/api/projects/{pid}/synthetic/review", json={"action": "approve", "min_rating": 8}).json()
    assert bulk["updated"] == 1
    assert client.patch(f"/api/synthetic/pairs/{first['id']}", json={"question": "  "}).status_code == 422

    # Generating again skips documents that already have pairs.
    again = client.post(f"/api/projects/{pid}/synthetic", json={"min_document_chars": 50})
    assert again.status_code == 422 and "no pairs yet" in again.json()["detail"]

    # Approved pairs in a dataset: alone, and added to the documents' own rows.
    res = client.post(f"/api/projects/{pid}/datasets",
                      json={"name": "syn", "format": "sft_messages", "target": "mlx", "synthetic": "only",
                            "system_prompt": "Be brief."}).json()
    assert res["status"] == "completed", res["message"]
    ds = client.get(f"/api/datasets/{res['result']['dataset_id']}").json()
    assert ds["row_count"] == 2
    rows = [r for split in ds["samples"].values() for r in split]
    assert {"role": "assistant", "content": "Edited answer."} in [m for r in rows for m in r["messages"]]
    assert ds["detected_fields"] == {"synthetic pairs (approved)": 2}

    res = client.post(f"/api/projects/{pid}/datasets",
                      json={"name": "mixed", "format": "cpt_text", "synthetic": "none"}).json()
    assert res["status"] == "completed"

    # Re-extraction replaces the documents: pairs and their review survive, unlinked.
    assert client.post(f"/api/projects/{pid}/process", json={"reprocess": True}).json()["status"] == "completed"
    pairs = client.get(f"/api/projects/{pid}/synthetic/pairs", params={"limit": 50}).json()["items"]
    assert len(pairs) == 4 and all(p["document_id"] is None for p in pairs)
    assert sum(p["status"] == "approved" for p in pairs) == 2 and {p["source_file"] for p in pairs} == {"s3.txt", "iam.txt"}
    res = client.post(f"/api/projects/{pid}/datasets",
                      json={"format": "sft_messages", "target": "hf", "synthetic": "only"}).json()
    assert res["status"] == "completed" and res["result"]["rows"] == 2


@sdk_only
def test_chain_of_thought_and_api_key_reaches_only_the_api(
    client: Any, real_sdk: None, fake_model: tuple[str, FakeModel],
) -> None:
    url, model = fake_model
    # API mode pointed at the fake server (a local URL may use http).
    client.put("/api/settings/llm", json={"mode": "api", "api_provider": "custom", "api_base_url": url,
                                          "api_model": "fake-8b", "api_key": "sk-secret-key-5678"})
    pid = _project(client, {"s3.txt": DOC_S3})
    job = client.post(f"/api/projects/{pid}/synthetic",
                      json={"kind": "cot", "judge": False, "min_document_chars": 50}).json()
    assert job["status"] == "completed", job["message"]
    assert {s["name"]: s["status"] for s in job["stages"]}["synthetic_judging"] == "skipped"
    assert set(model.auth_headers) == {"Bearer sk-secret-key-5678"}
    assert "sk-secret" not in json.dumps(job), "the key is not stored in the job"

    pair = client.get(f"/api/projects/{pid}/synthetic/pairs").json()["items"][0]
    assert pair["kind"] == "cot" and pair["reasoning"].startswith("Step 1") and pair["rating"] is None
    client.patch(f"/api/synthetic/pairs/{pair['id']}", json={"status": "approved"})
    res = client.post(f"/api/projects/{pid}/datasets",
                      json={"format": "sft_prompt_completion", "target": "hf", "synthetic": "only"}).json()
    ds = client.get(f"/api/datasets/{res['result']['dataset_id']}").json()
    completion = [r for split in ds["samples"].values() for r in split][0]["completion"]
    assert re.match(r"Step 1: .*\n\nAnswer: Because S3 fits the need\.$", completion, re.S)


@sdk_only
def test_unreachable_or_rejecting_model_fails_clearly(
    client: Any, real_sdk: None, fake_model: tuple[str, FakeModel],
) -> None:
    url, model = fake_model
    _use_local(client, url)
    pid = _project(client, {"s3.txt": DOC_S3})
    model.fail_all = True
    job = client.post(f"/api/projects/{pid}/synthetic", json={"min_document_chars": 50}).json()
    assert job["status"] == "failed"
    assert "did not answer a test request" in job["error"] or "did not answer a test request" in job["message"]
    assert client.get(f"/api/projects/{pid}/synthetic/summary").json()["total"] == 0


def test_integrations_list_the_synthetic_data_kit(client: Any) -> None:
    sdk = {s["name"]: s for s in client.get("/api/integrations").json()}["synthetic_data_kit"]
    assert sdk["integrated"] and sdk["phase"] == "Phase 4"
    info = client.get("/api/system/info").json()
    assert info["synthetic_defaults"]["pairs_per_document"] == 5 and "cot" in info["synthetic_kinds"]
