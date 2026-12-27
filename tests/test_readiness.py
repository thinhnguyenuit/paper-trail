import asyncio
import socket
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from typing import Literal, Self

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from paper_trail.app import api
from paper_trail.config import get_settings
from paper_trail.healthcheck.readiness import (
    DependencyCheck,
    ReadinessResponse,
    ReadinessSettings,
    check_model_provider,
    check_storage,
    get_readiness_settings,
    run_readiness_checks,
)
from paper_trail.healthcheck.router import get_readiness_checker


def _unused_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture
def clear_readiness_settings_cache() -> Iterator[None]:
    get_readiness_settings.cache_clear()
    try:
        yield
    finally:
        get_readiness_settings.cache_clear()


def test_liveness_ignores_unreachable_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    clear_readiness_settings_cache: None,
) -> None:
    closed_port = _unused_loopback_port()
    monkeypatch.setenv("DATABASE_URL", f"postgresql://user:super-secret-db-pass@127.0.0.1:{closed_port}/paper_trail")
    monkeypatch.setenv("PROVIDER_URL", f"http://127.0.0.1:{closed_port}/v1")
    monkeypatch.setenv("PROVIDER_KEY", "super-secret-provider-key")
    get_settings.cache_clear()
    try:
        with TestClient(api) as client:
            response = client.get("/health")
            assert response.status_code == 200
            assert response.json() == {"200": "Healthy"}
    finally:
        get_settings.cache_clear()


def test_readiness_endpoint_returns_200_when_all_checks_ok(
    sqlite_api: FastAPI,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def healthy_checker() -> ReadinessResponse:
        return ReadinessResponse(
            status="ready",
            checks={
                "storage": DependencyCheck(status="ok", latency_ms=1.2),
                "model": DependencyCheck(status="ok", latency_ms=3.4),
            },
        )

    monkeypatch.setitem(sqlite_api.dependency_overrides, get_readiness_checker, lambda: healthy_checker)
    with TestClient(sqlite_api) as client:
        response = client.get("/health/ready")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "checks": {
            "storage": {"status": "ok", "latency_ms": 1.2},
            "model": {"status": "ok", "latency_ms": 3.4},
        },
    }


@pytest.mark.parametrize(
    ("storage_status", "model_status"),
    [
        ("unavailable", "ok"),
        ("ok", "unavailable"),
        ("unavailable", "unavailable"),
    ],
)
def test_readiness_endpoint_returns_503_when_any_check_fails(
    sqlite_api: FastAPI,
    monkeypatch: pytest.MonkeyPatch,
    storage_status: Literal["ok", "unavailable"],
    model_status: Literal["ok", "unavailable"],
) -> None:
    async def degraded_checker() -> ReadinessResponse:
        return await run_readiness_checks(
            storage_check=lambda: asyncio.sleep(0, result=DependencyCheck(status=storage_status, latency_ms=1.0)),
            model_check=lambda: asyncio.sleep(0, result=DependencyCheck(status=model_status, latency_ms=2.0)),
        )

    monkeypatch.setitem(sqlite_api.dependency_overrides, get_readiness_checker, lambda: degraded_checker)
    with TestClient(sqlite_api) as client:
        response = client.get("/health/ready")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "not_ready"
    assert body["checks"]["storage"]["status"] == storage_status
    assert body["checks"]["model"]["status"] == model_status


def test_readiness_endpoint_timeout_bounding_and_no_secret_leaks(
    monkeypatch: pytest.MonkeyPatch,
    clear_readiness_settings_cache: None,
) -> None:
    db_secret = "ultra-secret-db-password-98765"
    provider_secret = "sk-ultra-secret-provider-key-54321"

    async def slow_connect(*args: object, **kwargs: object) -> object:
        await asyncio.sleep(5.0)
        raise AssertionError("unreachable")

    async def slow_get(self: httpx.AsyncClient, *args: object, **kwargs: object) -> httpx.Response:
        await asyncio.sleep(5.0)
        raise AssertionError("unreachable")

    monkeypatch.setattr("paper_trail.healthcheck.readiness.AsyncConnection.connect", slow_connect)
    monkeypatch.setattr(httpx.AsyncClient, "get", slow_get)
    monkeypatch.setenv("DATABASE_URL", f"postgresql://appuser:{db_secret}@db.example.com:5432/paper_trail")
    monkeypatch.setenv("PROVIDER_URL", "https://provider.example.com/v1")
    monkeypatch.setenv("PROVIDER_KEY", provider_secret)
    monkeypatch.setenv("READINESS_TIMEOUT_SECONDS", "0.2")
    get_settings.cache_clear()
    try:
        with TestClient(api) as client:
            start = time.monotonic()
            response = client.get("/health/ready")
            elapsed = time.monotonic() - start

        assert response.status_code == 503
        # Both probes have a 0.2s timeout and run concurrently; serial execution would take >= 0.4s.
        assert elapsed < 0.38
        assert db_secret not in response.text
        assert provider_secret not in response.text
        assert "db.example.com" not in response.text
        assert "provider.example.com" not in response.text

        body = response.json()
        assert body["status"] == "not_ready"
        assert set(body["checks"].keys()) == {"storage", "model"}
        assert body["checks"]["storage"]["status"] == "unavailable"
        assert body["checks"]["model"]["status"] == "unavailable"
        assert body["checks"]["storage"]["latency_ms"] >= 0
        assert body["checks"]["model"]["latency_ms"] >= 0
    finally:
        get_settings.cache_clear()


@pytest.mark.anyio
async def test_run_readiness_checks_executes_probes_concurrently() -> None:
    both_started = asyncio.Barrier(2)

    async def probe() -> DependencyCheck:
        await asyncio.wait_for(both_started.wait(), timeout=1.0)
        return DependencyCheck(status="ok", latency_ms=0.5)

    result = await run_readiness_checks(storage_check=probe, model_check=probe)
    assert result.status == "ready"
    assert result.checks["storage"].status == "ok"
    assert result.checks["model"].status == "ok"


@pytest.mark.anyio
async def test_check_model_provider_mock_transport_statuses() -> None:
    captured_headers: dict[str, str] = {}
    captured_urls: list[str] = []

    def ok_handler(request: httpx.Request) -> httpx.Response:
        captured_headers["authorization"] = request.headers.get("authorization", "")
        captured_urls.append(str(request.url))
        return httpx.Response(200, json={"data": []})

    ok_result = await check_model_provider(
        "https://api.example.com/v1/",
        "secret-api-key",
        timeout_seconds=1.0,
        transport=httpx.MockTransport(ok_handler),
    )
    assert ok_result.status == "ok"
    assert ok_result.latency_ms >= 0
    assert captured_headers["authorization"] == "Bearer secret-api-key"
    assert captured_urls == ["https://api.example.com/v1/models"]

    error_result = await check_model_provider(
        "https://api.example.com/v1",
        "secret-api-key",
        timeout_seconds=1.0,
        transport=httpx.MockTransport(lambda _req: httpx.Response(500, text="internal secret stacktrace")),
    )
    assert error_result.status == "unavailable"
    assert "stacktrace" not in error_result.model_dump_json()

    auth_error_result = await check_model_provider(
        "https://api.example.com/v1",
        "secret-api-key",
        timeout_seconds=1.0,
        transport=httpx.MockTransport(lambda _req: httpx.Response(401, text="invalid key")),
    )
    assert auth_error_result.status == "unavailable"


@pytest.mark.anyio
async def test_check_model_provider_timeout_and_connection_refused() -> None:
    async def slow_handler(_request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5.0)
        return httpx.Response(200)

    start = time.monotonic()
    timeout_result = await check_model_provider(
        "https://api.example.com/v1",
        "secret-api-key",
        timeout_seconds=0.1,
        transport=httpx.MockTransport(slow_handler),
    )
    elapsed = time.monotonic() - start
    assert timeout_result.status == "unavailable"
    assert elapsed < 0.5

    closed_port = _unused_loopback_port()
    refused_result = await check_model_provider(
        f"http://127.0.0.1:{closed_port}/v1",
        "secret-api-key",
        timeout_seconds=0.5,
    )
    assert refused_result.status == "unavailable"


@pytest.mark.anyio
async def test_check_model_provider_loopback_http_server() -> None:
    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/v1/models" and self.headers.get("Authorization") == "Bearer loopback-token":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"data":[]}')
            else:
                self.send_response(503)
                self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        ok = await check_model_provider(f"http://127.0.0.1:{port}/v1", "loopback-token", timeout_seconds=1.0)
        assert ok.status == "ok"

        bad_key = await check_model_provider(f"http://127.0.0.1:{port}/v1", "wrong-token", timeout_seconds=1.0)
        assert bad_key.status == "unavailable"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


@pytest.mark.anyio
async def test_check_storage_success_with_stub_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    executed_queries: list[str] = []

    class _FakeConnection:
        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def execute(self, query: str) -> None:
            executed_queries.append(query)

    async def fake_connect(conninfo: str, *, connect_timeout: int, autocommit: bool) -> _FakeConnection:
        assert conninfo == "postgresql://example/db"
        assert connect_timeout == 1
        assert autocommit is True
        return _FakeConnection()

    monkeypatch.setattr("paper_trail.healthcheck.readiness.AsyncConnection.connect", fake_connect)
    result = await check_storage("postgresql://example/db", timeout_seconds=0.5)
    assert result.status == "ok"
    assert result.latency_ms >= 0
    assert executed_queries == ["SELECT 1"]


@pytest.mark.anyio
async def test_check_storage_invalid_unreachable_and_stalled_dsn() -> None:
    invalid = await check_storage("not-a-valid-dsn", timeout_seconds=0.5)
    assert invalid.status == "unavailable"

    closed_port = _unused_loopback_port()
    refused = await check_storage(
        f"postgresql://user:secret-password@127.0.0.1:{closed_port}/paper_trail",
        timeout_seconds=0.5,
    )
    assert refused.status == "unavailable"
    assert "secret-password" not in refused.model_dump_json()

    stop_event = asyncio.Event()

    async def stall(_reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            await stop_event.wait()
        finally:
            writer.close()

    server = await asyncio.start_server(stall, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        start = time.monotonic()
        timed_out = await check_storage(
            f"postgresql://user:secret@127.0.0.1:{port}/paper_trail?sslmode=disable",
            timeout_seconds=0.15,
        )
        elapsed = time.monotonic() - start
        assert timed_out.status == "unavailable"
        assert elapsed < 0.6
    finally:
        stop_event.set()
        server.close()
        await server.wait_closed()


@pytest.mark.anyio
async def test_check_storage_against_real_postgres(postgres_url: str) -> None:
    result = await check_storage(postgres_url, timeout_seconds=2.0)
    assert result.status == "ok"
    assert result.latency_ms >= 0


def test_readiness_settings_validation(monkeypatch: pytest.MonkeyPatch, clear_readiness_settings_cache: None) -> None:
    monkeypatch.setenv("READINESS_TIMEOUT_SECONDS", "3.5")
    settings = get_readiness_settings()
    assert settings.readiness_timeout_seconds == 3.5

    with pytest.raises(ValidationError):
        ReadinessSettings(readiness_timeout_seconds=0)
    with pytest.raises(ValidationError):
        ReadinessSettings(readiness_timeout_seconds=float("nan"))


def test_readiness_openapi_contract() -> None:
    paths = api.openapi()["paths"]
    ready = paths["/health/ready"]["get"]["responses"]
    assert {"200", "503"} <= ready.keys()
    assert ready["200"]["content"]["application/json"]["schema"]
    assert ready["503"]["content"]["application/json"]["schema"]
