import asyncio
import json
import threading
from collections.abc import AsyncIterator
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from os import getenv
from types import TracebackType
from typing import Any, Literal, Self
from urllib.parse import urlsplit, urlunsplit
from uuid import UUID, uuid4

import httpx2
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from openai import AsyncOpenAI

from paper_trail.conversations.repository import ConversationTurn
from paper_trail.dependencies import get_ai_client
from paper_trail.integrations.llm.client import AIClient
from paper_trail.integrations.llm.exceptions import LLMInvalidResponse, LLMTimeout
from paper_trail.integrations.llm.openai import OpenAIClient, get_completed_reply
from tests.sqlite_repository import SQLiteConversationRepository

# Ollama added OpenAI-compatible POST /v1/responses support in v0.13.3.
PINNED_OLLAMA_VERSION = "0.40.26"
PINNED_OLLAMA_IMAGE = f"ollama/ollama:{PINNED_OLLAMA_VERSION}"
PINNED_OLLAMA_MODEL = "qwen2.5:0.5b"
DEFAULT_OLLAMA_PROVIDER_URL = "http://localhost:11434/v1"
DEFAULT_OLLAMA_PROVIDER_KEY = "ollama"
TRUNCATION_MAX_OUTPUT_TOKENS = 1
LIVE_TIMEOUT_SECONDS = 0.001

StubResponseMode = Literal["completed", "incomplete", "blank", "bad_request", "slow"]


def _ollama_compat_enabled() -> bool:
    return getenv("TEST_OLLAMA_COMPAT", "").strip().lower() in {"1", "true", "yes"}


live_ollama = pytest.mark.skipif(
    not _ollama_compat_enabled(),
    reason="Set TEST_OLLAMA_COMPAT=1 to run opt-in live Ollama compatibility smoke tests",
)


@dataclass(frozen=True, slots=True)
class LiveOllamaConfig:
    provider_url: str
    provider_key: str
    model: str
    expected_version: str | None


def _live_ollama_config() -> LiveOllamaConfig:
    expected_version = getenv("TEST_OLLAMA_EXPECTED_VERSION", "").strip() or None
    return LiveOllamaConfig(
        provider_url=getenv("TEST_PROVIDER_URL", "").strip() or DEFAULT_OLLAMA_PROVIDER_URL,
        provider_key=getenv("TEST_PROVIDER_KEY", "").strip() or DEFAULT_OLLAMA_PROVIDER_KEY,
        model=getenv("TEST_LLM_MODEL", "").strip() or PINNED_OLLAMA_MODEL,
        expected_version=expected_version,
    )


def derive_ollama_base_url(provider_url: str) -> str:
    parts = urlsplit(provider_url)
    path = parts.path.rstrip("/")
    if path == "/v1":
        path = ""
    elif path.endswith("/v1"):
        path = path.removesuffix("/v1")
    return urlunsplit((parts.scheme, parts.netloc, path, "", "")).rstrip("/")


def verify_ollama_version(provider_url: str, *, expected_version: str | None = None, timeout: float = 5.0) -> str:
    version_url = f"{derive_ollama_base_url(provider_url)}/api/version"
    response = httpx2.get(version_url, timeout=timeout)
    assert response.status_code == 200, f"Expected 200 from {version_url}, got {response.status_code}"
    payload = response.json()
    version = payload.get("version")
    assert isinstance(version, str) and version.strip(), f"Missing version in {version_url} payload: {payload!r}"
    if expected_version is not None:
        normalized_actual = version.strip().lstrip("v")
        normalized_expected = expected_version.strip().lstrip("v")
        assert normalized_actual == normalized_expected, (
            f"Expected Ollama version {normalized_expected!r} at {version_url}, got {normalized_actual!r}"
        )
    return version.strip()


def build_responses_payload(
    *,
    model: str,
    text: str,
    status: Literal["completed", "incomplete"] = "completed",
    incomplete_reason: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": "resp_compat_test",
        "created_at": 0,
        "model": model,
        "object": "response",
        "parallel_tool_calls": False,
        "tool_choice": "none",
        "tools": [],
        "status": status,
        "output": [
            {
                "id": "msg_compat_test",
                "type": "message",
                "role": "assistant",
                "status": status,
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
    }
    if incomplete_reason is not None:
        payload["incomplete_details"] = {"reason": incomplete_reason}
    return payload


class MaxOutputTokensTransport(httpx2.AsyncBaseTransport):
    """Injects `max_output_tokens` into `/responses` requests to test truncation end-to-end."""

    def __init__(self, max_output_tokens: int, wrapped: httpx2.AsyncBaseTransport | None = None) -> None:
        self.max_output_tokens = max_output_tokens
        self._wrapped = wrapped if wrapped is not None else httpx2.AsyncHTTPTransport()

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        if request.method == "POST" and request.url.path.rstrip("/").endswith("/responses"):
            body = json.loads(await request.aread())
            body["max_output_tokens"] = self.max_output_tokens
            headers = [(k, v) for k, v in request.headers.multi_items() if k.lower() != "content-length"]
            request = httpx2.Request(
                request.method,
                request.url,
                headers=headers,
                json=body,
                extensions=request.extensions,
            )
        return await self._wrapped.handle_async_request(request)

    async def aclose(self) -> None:
        await self._wrapped.aclose()


class _ResponsesHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(
        self,
        *,
        version: str,
        mode: StubResponseMode,
        reply_text: str,
    ) -> None:
        self.version = version
        self.mode = mode
        self.reply_text = reply_text
        self.recorded_requests: list[dict[str, Any]] = []
        self.release_slow = threading.Event()
        super().__init__(("127.0.0.1", 0), _ResponsesRequestHandler)


class _ResponsesRequestHandler(BaseHTTPRequestHandler):
    @property
    def _stub_server(self) -> _ResponsesHTTPServer:
        assert isinstance(self.server, _ResponsesHTTPServer)
        return self.server

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _write_json(self, status_code: int, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload).encode("utf-8")
        try:
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)
        except BrokenPipeError, ConnectionResetError:
            return

    def do_GET(self) -> None:
        if self.path == "/api/version":
            self._write_json(200, {"version": self._stub_server.version})
            return
        self._write_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path != "/v1/responses":
            self._write_json(404, {"error": "not found"})
            return

        content_length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(content_length)
        request_payload = json.loads(raw_body.decode("utf-8"))
        self._stub_server.recorded_requests.append(request_payload)
        model = str(request_payload.get("model", PINNED_OLLAMA_MODEL))

        if self._stub_server.mode == "slow":
            self._stub_server.release_slow.wait(timeout=5.0)
            self._write_json(200, build_responses_payload(model=model, text=self._stub_server.reply_text))
            return

        if self._stub_server.mode == "bad_request":
            self._write_json(
                400,
                {"error": {"message": "synthetic upstream bad request detail", "type": "invalid_request_error"}},
            )
            return

        if self._stub_server.mode == "incomplete":
            self._write_json(
                200,
                build_responses_payload(
                    model=model,
                    text="Partial truncated reply",
                    status="incomplete",
                    incomplete_reason="max_output_tokens",
                ),
            )
            return

        if self._stub_server.mode == "blank":
            self._write_json(200, build_responses_payload(model=model, text=" \n\t ", status="completed"))
            return

        self._write_json(
            200, build_responses_payload(model=model, text=self._stub_server.reply_text, status="completed")
        )


class StubResponsesServer:
    """Lightweight loopback server implementing Ollama's `/api/version` and `/v1/responses`."""

    def __init__(
        self,
        *,
        version: str = PINNED_OLLAMA_VERSION,
        mode: StubResponseMode = "completed",
        reply_text: str = "A balance sheet summarizes assets, liabilities, and equity.",
    ) -> None:
        self._server = _ResponsesHTTPServer(version=version, mode=mode, reply_text=reply_text)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    @property
    def provider_url(self) -> str:
        return f"{self.base_url}/v1"

    @property
    def recorded_requests(self) -> list[dict[str, Any]]:
        return self._server.recorded_requests

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self._server.release_slow.set()
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)


# ---------------------------------------------------------------------------
# Deterministic local HTTP contract tests (always executed by pytest)
# ---------------------------------------------------------------------------


def test_pinned_ollama_defaults() -> None:
    parts = PINNED_OLLAMA_VERSION.split(".")
    assert len(parts) == 3
    assert all(part.isdigit() for part in parts)
    assert PINNED_OLLAMA_IMAGE.startswith("ollama/ollama:")
    assert PINNED_OLLAMA_IMAGE.removeprefix("ollama/ollama:") == PINNED_OLLAMA_VERSION
    assert ":" in PINNED_OLLAMA_MODEL
    assert not PINNED_OLLAMA_MODEL.endswith(":latest")


def test_verify_ollama_version_helper(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    assert derive_ollama_base_url("http://localhost:11434/v1") == "http://localhost:11434"
    assert derive_ollama_base_url("http://localhost:11434/v1/") == "http://localhost:11434"
    assert derive_ollama_base_url("http://localhost:11434/ollama/v1/") == "http://localhost:11434/ollama"

    with StubResponsesServer(version=PINNED_OLLAMA_VERSION) as server:
        assert verify_ollama_version(server.provider_url) == PINNED_OLLAMA_VERSION
        assert verify_ollama_version(server.provider_url, expected_version=PINNED_OLLAMA_VERSION) == (
            PINNED_OLLAMA_VERSION
        )
        assert verify_ollama_version(server.provider_url, expected_version=f"v{PINNED_OLLAMA_VERSION}") == (
            PINNED_OLLAMA_VERSION
        )
        with pytest.raises(AssertionError, match="Expected Ollama version"):
            verify_ollama_version(server.provider_url, expected_version="0.0.0")


@pytest.mark.anyio
async def test_contract_completed_openai_client() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        assert request.method == "POST"
        assert request.url.path == "/v1/responses"
        payload = json.loads(request.content.decode("utf-8"))
        captured.append(payload)
        return httpx2.Response(
            200,
            json=build_responses_payload(
                model=payload["model"],
                text="Assets equal liabilities plus equity.",
                status="completed",
            ),
        )

    async with (
        httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http_client,
        AsyncOpenAI(
            base_url=DEFAULT_OLLAMA_PROVIDER_URL,
            api_key=DEFAULT_OLLAMA_PROVIDER_KEY,
            max_retries=0,
            http_client=http_client,
        ) as sdk_client,
    ):
        client = OpenAIClient(sdk_client)
        reply = await client.chat(
            [{"role": "user", "content": "State the accounting equation."}],
            model=PINNED_OLLAMA_MODEL,
        )

    assert reply == "Assets equal liabilities plus equity."
    assert captured == [
        {
            "model": PINNED_OLLAMA_MODEL,
            "input": [{"role": "user", "content": "State the accounting equation."}],
        }
    ]


def test_contract_completed_multiturn_api(
    sqlite_api: FastAPI,
    sqlite_repository: SQLiteConversationRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("LLM_MAX_RETRIES", "0")

    with StubResponsesServer(mode="completed", reply_text="Synthetic financial summary.") as server:
        monkeypatch.setenv("PROVIDER_URL", server.provider_url)
        with TestClient(sqlite_api) as client:
            first = client.post("/v1/chat", json={"msg": "What is a balance sheet?", "model": PINNED_OLLAMA_MODEL})
            assert first.status_code == 200, first.text
            conversation_id = first.json()["conversation_id"]
            second = client.post(
                "/v1/chat",
                json={
                    "msg": "How does it relate to cash flow?",
                    "model": PINNED_OLLAMA_MODEL,
                    "conversation_id": conversation_id,
                },
            )

    assert second.status_code == 200, second.text
    assert second.json() == {"reply": "Synthetic financial summary.", "conversation_id": conversation_id}
    assert server.recorded_requests[0]["input"] == [{"role": "user", "content": "What is a balance sheet?"}]
    assert server.recorded_requests[1]["input"] == [
        {"role": "user", "content": "What is a balance sheet?"},
        {"role": "assistant", "content": "Synthetic financial summary."},
        {"role": "user", "content": "How does it relate to cash flow?"},
    ]
    assert asyncio.run(sqlite_repository.get_turns(UUID(conversation_id))) == [
        ConversationTurn(0, "What is a balance sheet?", "Synthetic financial summary."),
        ConversationTurn(1, "How does it relate to cash flow?", "Synthetic financial summary."),
    ]


@pytest.mark.anyio
async def test_contract_truncated_response_openai_client() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        payload = json.loads(request.content.decode("utf-8"))
        captured.append(payload)
        return httpx2.Response(
            200,
            json=build_responses_payload(
                model=payload["model"],
                text="One",
                status="incomplete",
                incomplete_reason="max_output_tokens",
            ),
        )

    transport = MaxOutputTokensTransport(TRUNCATION_MAX_OUTPUT_TOKENS, wrapped=httpx2.MockTransport(handler))
    async with (
        httpx2.AsyncClient(transport=transport) as http_client,
        AsyncOpenAI(
            base_url=DEFAULT_OLLAMA_PROVIDER_URL,
            api_key=DEFAULT_OLLAMA_PROVIDER_KEY,
            max_retries=0,
            http_client=http_client,
        ) as sdk_client,
    ):
        client = OpenAIClient(sdk_client)
        with pytest.raises(LLMInvalidResponse):
            await client.chat(
                [{"role": "user", "content": "Count from 1 to 200 in words."}],
                model=PINNED_OLLAMA_MODEL,
            )

    assert len(captured) == 1
    assert captured[0]["max_output_tokens"] == TRUNCATION_MAX_OUTPUT_TOKENS


@pytest.mark.parametrize("mode", ["incomplete", "blank", "bad_request"])
def test_contract_truncated_and_invalid_responses_api(
    mode: StubResponseMode,
    sqlite_api: FastAPI,
    sqlite_repository: SQLiteConversationRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conversation_id = uuid4()
    assert asyncio.run(sqlite_repository.append_turn(conversation_id, 0, "Initial question", "Initial reply"))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("LLM_MAX_RETRIES", "0")

    with StubResponsesServer(mode=mode) as server:
        monkeypatch.setenv("PROVIDER_URL", server.provider_url)
        with TestClient(sqlite_api) as client:
            response = client.post(
                "/v1/chat",
                json={
                    "msg": "Follow-up prompt",
                    "model": PINNED_OLLAMA_MODEL,
                    "conversation_id": str(conversation_id),
                },
            )

    assert response.status_code == 502
    assert response.json() == {"detail": "Invalid model response"}
    assert "Partial truncated reply" not in response.text
    assert "synthetic upstream bad request detail" not in response.text
    assert asyncio.run(sqlite_repository.get_turns(conversation_id)) == [
        ConversationTurn(0, "Initial question", "Initial reply")
    ]


@pytest.mark.anyio
async def test_contract_timeout_openai_client() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("Synthetic timeout", request=request)

    async with (
        httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http_client,
        AsyncOpenAI(
            base_url=DEFAULT_OLLAMA_PROVIDER_URL,
            api_key=DEFAULT_OLLAMA_PROVIDER_KEY,
            timeout=0.05,
            max_retries=0,
            http_client=http_client,
        ) as sdk_client,
    ):
        client = OpenAIClient(sdk_client)
        with pytest.raises(LLMTimeout):
            await client.chat(
                [{"role": "user", "content": "Explain cash flow statements."}],
                model=PINNED_OLLAMA_MODEL,
            )


def test_contract_timeout_api(
    sqlite_api: FastAPI,
    sqlite_repository: SQLiteConversationRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conversation_id = uuid4()
    assert asyncio.run(sqlite_repository.append_turn(conversation_id, 0, "Initial question", "Initial reply"))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "0.05")
    monkeypatch.setenv("LLM_MAX_RETRIES", "0")

    with StubResponsesServer(mode="slow") as server:
        monkeypatch.setenv("PROVIDER_URL", server.provider_url)
        with TestClient(sqlite_api) as client:
            response = client.post(
                "/v1/chat",
                json={
                    "msg": "Trigger timeout",
                    "model": PINNED_OLLAMA_MODEL,
                    "conversation_id": str(conversation_id),
                },
            )

    assert response.status_code == 504
    assert response.json() == {"detail": "Model request timed out"}
    assert asyncio.run(sqlite_repository.get_turns(conversation_id)) == [
        ConversationTurn(0, "Initial question", "Initial reply")
    ]


# ---------------------------------------------------------------------------
# Opt-in live Ollama compatibility smoke tests (TEST_OLLAMA_COMPAT=1)
# ---------------------------------------------------------------------------


@live_ollama
def test_live_ollama_version() -> None:
    config = _live_ollama_config()
    version = verify_ollama_version(config.provider_url, expected_version=config.expected_version)
    assert version


@live_ollama
@pytest.mark.anyio
async def test_live_ollama_completed_client() -> None:
    config = _live_ollama_config()
    async with AsyncOpenAI(
        base_url=config.provider_url,
        api_key=config.provider_key,
        timeout=60,
        max_retries=0,
    ) as sdk_client:
        client = OpenAIClient(sdk_client)
        reply = await client.chat(
            [{"role": "user", "content": "Reply with the single word OK."}],
            model=config.model,
        )
    assert reply.strip()


@live_ollama
def test_live_ollama_completed_multiturn_api(
    sqlite_api: FastAPI,
    sqlite_repository: SQLiteConversationRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _live_ollama_config()
    monkeypatch.setenv("PROVIDER_URL", config.provider_url)
    monkeypatch.setenv("PROVIDER_KEY", config.provider_key)
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "60")
    monkeypatch.setenv("LLM_MAX_RETRIES", "0")

    first_message = "Say hello in one short sentence."
    second_message = "Say goodbye in one short sentence."
    with TestClient(sqlite_api) as client:
        first = client.post("/v1/chat", json={"msg": first_message, "model": config.model})
        assert first.status_code == 200, first.text
        conversation_id = first.json()["conversation_id"]
        assert first.json()["reply"].strip()
        second = client.post(
            "/v1/chat",
            json={"msg": second_message, "model": config.model, "conversation_id": conversation_id},
        )
    assert second.status_code == 200, second.text
    assert second.json()["conversation_id"] == conversation_id
    assert second.json()["reply"].strip()
    assert asyncio.run(sqlite_repository.get_turns(UUID(conversation_id))) == [
        ConversationTurn(0, first_message, first.json()["reply"]),
        ConversationTurn(1, second_message, second.json()["reply"]),
    ]


@live_ollama
@pytest.mark.anyio
async def test_live_ollama_truncated_response_client() -> None:
    config = _live_ollama_config()
    async with AsyncOpenAI(
        base_url=config.provider_url,
        api_key=config.provider_key,
        timeout=60,
        max_retries=0,
    ) as sdk_client:
        response = await sdk_client.responses.create(
            model=config.model,
            input=[{"role": "user", "content": "Count from 1 to 200, writing every number out in words."}],
            max_output_tokens=TRUNCATION_MAX_OUTPUT_TOKENS,
        )
    assert response.status == "incomplete"
    assert response.incomplete_details is not None
    assert response.incomplete_details.reason == "max_output_tokens"
    with pytest.raises(LLMInvalidResponse):
        get_completed_reply(response)


@live_ollama
def test_live_ollama_truncated_response_api(
    sqlite_api: FastAPI,
    sqlite_repository: SQLiteConversationRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _live_ollama_config()
    conversation_id = uuid4()
    assert asyncio.run(sqlite_repository.append_turn(conversation_id, 0, "Initial question", "Initial reply"))

    async def get_truncated_ai_client() -> AsyncIterator[AIClient]:
        async with (
            httpx2.AsyncClient(transport=MaxOutputTokensTransport(TRUNCATION_MAX_OUTPUT_TOKENS)) as http_client,
            AsyncOpenAI(
                base_url=config.provider_url,
                api_key=config.provider_key,
                timeout=60,
                max_retries=0,
                http_client=http_client,
            ) as sdk_client,
        ):
            yield OpenAIClient(sdk_client)

    monkeypatch.setitem(sqlite_api.dependency_overrides, get_ai_client, get_truncated_ai_client)
    with TestClient(sqlite_api) as client:
        response = client.post(
            "/v1/chat",
            json={
                "msg": "Count from 1 to 200, writing every number out in words.",
                "model": config.model,
                "conversation_id": str(conversation_id),
            },
        )

    assert response.status_code == 502, response.text
    assert response.json() == {"detail": "Invalid model response"}
    assert asyncio.run(sqlite_repository.get_turns(conversation_id)) == [
        ConversationTurn(0, "Initial question", "Initial reply")
    ]


@live_ollama
@pytest.mark.anyio
async def test_live_ollama_timeout_client() -> None:
    config = _live_ollama_config()
    async with AsyncOpenAI(
        base_url=config.provider_url,
        api_key=config.provider_key,
        timeout=LIVE_TIMEOUT_SECONDS,
        max_retries=0,
    ) as sdk_client:
        client = OpenAIClient(sdk_client)
        with pytest.raises(LLMTimeout):
            await client.chat(
                [{"role": "user", "content": "Explain balance sheets, income statements, and cash flows in detail."}],
                model=config.model,
            )


@live_ollama
def test_live_ollama_timeout_api(
    sqlite_api: FastAPI,
    sqlite_repository: SQLiteConversationRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _live_ollama_config()
    conversation_id = uuid4()
    assert asyncio.run(sqlite_repository.append_turn(conversation_id, 0, "Initial question", "Initial reply"))
    monkeypatch.setenv("PROVIDER_URL", config.provider_url)
    monkeypatch.setenv("PROVIDER_KEY", config.provider_key)
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", str(LIVE_TIMEOUT_SECONDS))
    monkeypatch.setenv("LLM_MAX_RETRIES", "0")

    with TestClient(sqlite_api) as client:
        response = client.post(
            "/v1/chat",
            json={
                "msg": "Explain balance sheets, income statements, and cash flows in detail.",
                "model": config.model,
                "conversation_id": str(conversation_id),
            },
        )

    assert response.status_code == 504, response.text
    assert response.json() == {"detail": "Model request timed out"}
    assert asyncio.run(sqlite_repository.get_turns(conversation_id)) == [
        ConversationTurn(0, "Initial question", "Initial reply")
    ]
