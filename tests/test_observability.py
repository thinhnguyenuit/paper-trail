import json
import logging
import sys
from collections.abc import Sequence
from typing import Any
from unittest.mock import create_autospec
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from sqlalchemy.exc import OperationalError
from starlette.types import Message, Receive, Scope, Send

from paper_trail.config import get_settings
from paper_trail.conversations.repository import ConversationRepository
from paper_trail.dependencies import get_ai_client, get_conversation_repository
from paper_trail.integrations.llm.client import AIClient
from paper_trail.integrations.llm.exceptions import LLMError, LLMInvalidResponse, LLMTimeout, LLMUnavailable
from paper_trail.integrations.llm.schema import ChatMessage
from paper_trail.observability import (
    ALLOWED_LOG_FIELDS,
    LOGGER_NAME,
    PROMETHEUS_CONTENT_TYPE,
    REQUEST_ID_HEADER,
    JsonFormatter,
    MetricsRegistry,
    ObservabilityMiddleware,
    configure_logging,
    configure_observability,
    get_metrics_registry,
    get_request_id,
    is_valid_request_id,
    log_request_completed,
    log_structured_error,
    normalize_request_id,
    normalize_route_path,
    record_span_error,
    redact_sensitive_text,
    reset_metrics,
    reset_request_id,
    safe_span_attributes,
    set_request_id,
)
from tests.conftest import make_auth_headers


class _StubAIClient:
    def __init__(self, *, reply: str | None = None, error: Exception | None = None) -> None:
        self._reply = reply
        self._error = error

    async def chat(self, messages: Sequence[ChatMessage], *, model: str) -> str:
        if self._error is not None:
            raise self._error
        assert self._reply is not None
        return self._reply


@pytest.fixture(autouse=True)
def _clean_metrics() -> Any:
    reset_metrics()
    yield
    reset_metrics()


@pytest.fixture
def span_exporter(monkeypatch: pytest.MonkeyPatch) -> InMemorySpanExporter:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(trace, "get_tracer", provider.get_tracer)
    return exporter


def _format_records(records: list[logging.LogRecord]) -> list[dict[str, Any]]:
    formatter = JsonFormatter()
    return [json.loads(formatter.format(record)) for record in records if record.name == LOGGER_NAME]


def test_request_id_context_and_validation() -> None:
    assert get_request_id() is None
    token = set_request_id("req_test-123")
    try:
        assert get_request_id() == "req_test-123"
    finally:
        reset_request_id(token)
    assert get_request_id() is None

    assert is_valid_request_id("abc-123_XYZ")
    assert is_valid_request_id("a" * 64)
    assert not is_valid_request_id(None)
    assert not is_valid_request_id("")
    assert not is_valid_request_id("a" * 65)
    assert not is_valid_request_id("bad id")
    assert not is_valid_request_id("bad\r\nid")
    assert not is_valid_request_id("bad/id")

    assert normalize_request_id("valid-id_1") == "valid-id_1"
    generated = normalize_request_id("invalid header value!")
    assert UUID(generated).version == 4
    assert UUID(normalize_request_id(None)).version == 4


def test_request_id_middleware_propagation_and_rejection(api_client: TestClient) -> None:
    # Missing header -> generates UUID4
    response = api_client.get("/health")
    assert response.status_code == 200
    generated_id = response.headers[REQUEST_ID_HEADER]
    assert UUID(generated_id).version == 4
    assert get_request_id() is None

    # Valid inbound header -> echoed back
    custom_id = "trace-client_01"
    propagated = api_client.get("/health", headers={REQUEST_ID_HEADER: custom_id})
    assert propagated.status_code == 200
    assert propagated.headers[REQUEST_ID_HEADER] == custom_id

    # Invalid inbound headers -> rejected and replaced with UUID4
    for bad_id in ("too long " + "x" * 70, "has space", "sql;drop", "a/b/c"):
        replaced = api_client.get("/health", headers={REQUEST_ID_HEADER: bad_id})
        assert replaced.status_code == 200
        returned_id = replaced.headers[REQUEST_ID_HEADER]
        assert returned_id != bad_id
        assert UUID(returned_id).version == 4

    # Present on 4xx error responses (404 and 422)
    not_found = api_client.post(
        "/v1/chat",
        json={"msg": "Follow-up", "model": "test-model", "conversation_id": str(uuid4())},
        headers={**make_auth_headers(), REQUEST_ID_HEADER: "err-404-id"},
    )
    assert not_found.status_code == 404
    assert not_found.headers[REQUEST_ID_HEADER] == "err-404-id"

    invalid = api_client.post("/v1/chat", json={}, headers={**make_auth_headers(), REQUEST_ID_HEADER: "err-422-id"})
    assert invalid.status_code == 422
    assert invalid.headers[REQUEST_ID_HEADER] == "err-422-id"


def test_redact_sensitive_text_and_json_formatter() -> None:
    raw = (
        "Authorization: Bearer tok_super_secret_123 "
        "Basic dXNlcjpwYXNz "
        "postgresql://neondb_owner:MY_DB_PASS@ep-example.neon.tech/neondb?sslmode=require "
        "https://alice:http_secret@api.example.com/v1 "
        "api_key=MY_API_KEY password='QUOTED_PASS' token=MY_TOKEN sk-proj-1234567890abcdef"
    )
    sanitized = redact_sensitive_text(raw)
    for secret in (
        "tok_super_secret_123",
        "dXNlcjpwYXNz",
        "neondb_owner:MY_DB_PASS",
        "MY_DB_PASS",
        "alice:http_secret",
        "http_secret",
        "MY_API_KEY",
        "QUOTED_PASS",
        "MY_TOKEN",
        "sk-proj-1234567890abcdef",
    ):
        assert secret not in sanitized
    assert "[REDACTED]" in sanitized

    # JsonFormatter only allows allowlisted fields, ignores non-allowlisted extras, bools, and exc_info
    formatter = JsonFormatter()
    token = set_request_id("ctx-req-42")
    try:
        try:
            raise ValueError("RAW_EXC_SECRET_VALUE")
        except ValueError:
            record = logging.LogRecord(
                name=LOGGER_NAME,
                level=logging.ERROR,
                pathname=__file__,
                lineno=1,
                msg="fallback_msg password=INLINE_SECRET",
                args=(),
                exc_info=sys.exc_info(),
            )
        record.msg_body = "NEVER_LOG_THIS"
        record.database_url = "postgresql://u:SECRET@host/db"
        record.status_code = True  # bool must be ignored even though isinstance(True, int)
        record.method = "POST"
        formatted = formatter.format(record)
    finally:
        reset_request_id(token)

    parsed = json.loads(formatted)
    assert set(parsed) <= ALLOWED_LOG_FIELDS
    assert parsed["request_id"] == "ctx-req-42"
    assert parsed["method"] == "POST"
    assert "status_code" not in parsed
    assert "msg_body" not in parsed
    assert "database_url" not in parsed
    assert "INLINE_SECRET" not in formatted
    assert "RAW_EXC_SECRET_VALUE" not in formatted
    assert "NEVER_LOG_THIS" not in formatted
    assert "SECRET" not in formatted


def test_safe_span_attributes_and_configure_logging_idempotent() -> None:
    filtered = safe_span_attributes(
        {
            "request.id": "req-1",
            "http.request.method": "POST",
            "url.path": "/v1/chat",
            "http.response.status_code": 200,
            "error.type": None,
            "msg": "secret prompt",
            "reply": "secret reply",
            "db.statement": "SELECT * FROM conversation_turns",
            "provider_key": "sk-1234567890",
        }
    )
    assert filtered == {
        "request.id": "req-1",
        "http.request.method": "POST",
        "url.path": "/v1/chat",
        "http.response.status_code": 200,
    }
    assert safe_span_attributes({"http.response.status_code": True}) == {}
    assert safe_span_attributes({"http.response.status_code": "200"}) == {}

    # record_span_error is a safe no-op when no recording span is active
    record_span_error(error_type="RuntimeError", status_code=500)

    # configure_logging attaches at most one JsonFormatter handler
    custom_logger = logging.getLogger("paper_trail.test_idempotent_logger")
    custom_logger.handlers.clear()
    configure_logging(custom_logger)
    configure_logging(custom_logger)
    assert len(custom_logger.handlers) == 1
    assert isinstance(custom_logger.handlers[0].formatter, JsonFormatter)


def test_direct_logging_helpers_respect_optional_fields(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        log_request_completed(method="GET", path="/health", status_code=200, duration_ms=1.2346)
        log_structured_error(error_type="CustomError", error_category="custom_cat", duration_ms=2.5)

    entries = _format_records(caplog.records)
    assert len(entries) == 2
    assert entries[0]["event"] == "request_completed"
    assert entries[0]["duration_ms"] == 1.235
    assert "request_id" not in entries[0]
    assert entries[1]["event"] == "request_error"
    assert entries[1]["error_type"] == "CustomError"
    assert entries[1]["error_category"] == "custom_cat"
    assert entries[1]["duration_ms"] == 2.5


def test_metrics_registry_route_normalization_and_endpoint(api_client: TestClient) -> None:
    assert normalize_route_path("") == "/"
    assert normalize_route_path("relative/path") == "/relative/path"
    assert normalize_route_path("/v1/items/123/details?token=SECRET") == "/v1/items/{id}/details"
    assert (
        normalize_route_path(f"/v1/conversations/{uuid4()}/turns", route_template=None)
        == "/v1/conversations/{uuid}/turns"
    )
    assert normalize_route_path("/v1/chat", route_template="/v1/chat") == "/v1/chat"

    registry = MetricsRegistry(latency_buckets_ms=(10.0, 50.0))
    registry.record_request(method="get", route="/health", status_code=200, duration_ms=12.5)
    registry.record_request(method="get", route="/health", status_code=200, duration_ms=4.0)
    registry.record_request(method="post", route="/v1/chat", status_code=422, duration_ms=60.0)
    registry.record_request(method="post", route="/v1/chat", status_code=503, duration_ms=15.0)
    registry.record_error(method="post", route="/v1/chat", error_category="llm_unavailable")

    snap = registry.snapshot()
    assert snap["requests"] == [
        {"method": "GET", "route": "/health", "status_code": 200, "count": 2},
        {"method": "POST", "route": "/v1/chat", "status_code": 422, "count": 1},
        {"method": "POST", "route": "/v1/chat", "status_code": 503, "count": 1},
    ]
    assert snap["failures"] == [
        {"method": "POST", "route": "/v1/chat", "status_class": "4xx", "count": 1},
        {"method": "POST", "route": "/v1/chat", "status_class": "5xx", "count": 1},
    ]
    assert snap["error_categories"] == [
        {"method": "POST", "route": "/v1/chat", "error_category": "llm_unavailable", "count": 1}
    ]
    health_latency = snap["latency"][0]
    assert health_latency["count"] == 2
    assert health_latency["min_ms"] == 4.0
    assert health_latency["max_ms"] == 12.5
    assert health_latency["sum_ms"] == 16.5
    assert health_latency["buckets"] == {"10.0": 1, "50.0": 2, "+Inf": 2}

    # Exercise live GET /metrics endpoint and raw UUID normalization
    raw_uuid = str(uuid4())
    assert api_client.get("/health").status_code == 200
    assert api_client.get(f"/unknown/{raw_uuid}").status_code == 404

    metrics_response = api_client.get("/metrics")
    assert metrics_response.status_code == 200
    assert metrics_response.headers["content-type"] == PROMETHEUS_CONTENT_TYPE
    body = metrics_response.text
    assert 'paper_trail_http_requests_total{method="GET",route="/health",status_code="200"} 1' in body
    assert 'paper_trail_http_requests_total{method="GET",route="/unknown/{uuid}",status_code="404"} 1' in body
    assert 'paper_trail_http_failures_total{method="GET",route="/unknown/{uuid}",status_class="4xx"} 1' in body
    assert "paper_trail_http_request_duration_ms_bucket{" in body
    assert "paper_trail_http_request_duration_ms_sum{" in body
    assert "paper_trail_http_request_duration_ms_count{" in body
    assert raw_uuid not in body


@pytest.mark.parametrize(
    ("exc_factory", "expected_status", "expected_detail", "expected_category"),
    [
        (lambda: LLMTimeout("RAW_PROVIDER_TIMEOUT_SECRET"), 504, "Model request timed out", "llm_timeout"),
        (lambda: LLMUnavailable("RAW_PROVIDER_UNAVAILABLE_SECRET"), 503, "Model unavailable", "llm_unavailable"),
        (
            lambda: LLMInvalidResponse("RAW_PROVIDER_INVALID_SECRET"),
            502,
            "Invalid model response",
            "llm_invalid_response",
        ),
    ],
)
def test_llm_errors_emit_privacy_safe_logs_metrics_and_spans(
    sqlite_api: FastAPI,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    span_exporter: InMemorySpanExporter,
    exc_factory: Any,
    expected_status: int,
    expected_detail: str,
    expected_category: str,
) -> None:
    exc: LLMError = exc_factory()
    sentinel_secret = str(exc)

    def _override_ai() -> AIClient:
        return _StubAIClient(error=exc)

    monkeypatch.setitem(sqlite_api.dependency_overrides, get_ai_client, _override_ai)
    with caplog.at_level(logging.INFO, logger=LOGGER_NAME), TestClient(sqlite_api) as client:
        response = client.post(
            "/v1/chat",
            json={"msg": "SENSITIVE_PROMPT_TEXT", "model": "test-model"},
            headers={**make_auth_headers(), REQUEST_ID_HEADER: f"llm-{expected_status}"},
        )

    assert response.status_code == expected_status
    assert response.json() == {"detail": expected_detail}
    assert response.headers[REQUEST_ID_HEADER] == f"llm-{expected_status}"
    assert sentinel_secret not in response.text
    assert "SENSITIVE_PROMPT_TEXT" not in response.text

    entries = _format_records(caplog.records)
    error_entries = [entry for entry in entries if entry["event"] == "llm_error"]
    completed_entries = [entry for entry in entries if entry["event"] == "request_completed"]
    assert len(error_entries) == 1
    assert len(completed_entries) == 1

    assert error_entries[0]["error_type"] == type(exc).__name__
    assert error_entries[0]["error_category"] == expected_category
    assert error_entries[0]["status_code"] == expected_status
    assert error_entries[0]["request_id"] == f"llm-{expected_status}"
    assert error_entries[0]["path"] == "/v1/chat"

    snapshot = get_metrics_registry().snapshot()
    assert {"method": "POST", "route": "/v1/chat", "error_category": expected_category, "count": 1} in snapshot[
        "error_categories"
    ]
    assert {"method": "POST", "route": "/v1/chat", "status_class": "5xx", "count": 1} in snapshot["failures"]

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description is None
    assert span.events == ()
    attrs = dict(span.attributes or {})
    assert attrs["error.type"] == type(exc).__name__
    assert attrs["http.response.status_code"] == expected_status
    assert attrs["request.id"] == f"llm-{expected_status}"
    assert sentinel_secret not in str(attrs)
    assert "SENSITIVE_PROMPT_TEXT" not in str(attrs)


def test_privacy_guarantees_across_success_llm_and_postgres_failures(
    sqlite_api: FastAPI,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    span_exporter: InMemorySpanExporter,
) -> None:
    msg_sentinel = "SENTINEL_USER_MSG_MERGER_Q4_CONFIDENTIAL"
    reply_sentinel = "SENTINEL_ASSISTANT_REPLY_EBITDA_42B"
    provider_key_sentinel = "sk-SENTINEL_PROVIDER_KEY_987654321"
    db_pass_sentinel = "SUPER_SECRET_DB_PASS_NEON_99"
    provider_error_sentinel = "RAW_PROVIDER_SECRET_BODY_LEAK_CHECK"
    db_sql_msg_sentinel = "TOP_SECRET_FINANCIAL_DATA_SQL_PARAM"
    db_sql_reply_sentinel = "TOP_SECRET_ASSISTANT_REPLY_SQL_PARAM"

    sentinels = (
        msg_sentinel,
        reply_sentinel,
        provider_key_sentinel,
        db_pass_sentinel,
        provider_error_sentinel,
        db_sql_msg_sentinel,
        db_sql_reply_sentinel,
    )

    monkeypatch.setenv("PROVIDER_KEY", provider_key_sentinel)
    monkeypatch.setenv("DATABASE_URL", f"postgresql://neondb_owner:{db_pass_sentinel}@ep-test.neon.tech/neondb")
    get_settings.cache_clear()

    # 1. Successful chat turn
    monkeypatch.setitem(sqlite_api.dependency_overrides, get_ai_client, lambda: _StubAIClient(reply=reply_sentinel))
    with caplog.at_level(logging.DEBUG):
        with TestClient(sqlite_api) as client:
            ok_resp = client.post(
                "/v1/chat",
                json={"msg": msg_sentinel, "model": "test-model"},
                headers={
                    **make_auth_headers(),
                    REQUEST_ID_HEADER: "priv-ok-1",
                    "X-Provider-Key": provider_key_sentinel,
                },
            )
            assert ok_resp.status_code == 200
            assert ok_resp.json()["reply"] == reply_sentinel
            assert ok_resp.headers[REQUEST_ID_HEADER] == "priv-ok-1"

        # 2. LLM provider error containing secret provider body
        monkeypatch.setitem(
            sqlite_api.dependency_overrides,
            get_ai_client,
            lambda: _StubAIClient(error=LLMUnavailable(provider_error_sentinel)),
        )
        with TestClient(sqlite_api) as client:
            llm_err_resp = client.post(
                "/v1/chat",
                json={"msg": msg_sentinel, "model": "test-model"},
                headers={**make_auth_headers(), REQUEST_ID_HEADER: "priv-llm-503"},
            )
            assert llm_err_resp.status_code == 503
            assert llm_err_resp.json() == {"detail": "Model unavailable"}
            assert llm_err_resp.headers[REQUEST_ID_HEADER] == "priv-llm-503"

        # 3. Unexpected Postgres OperationalError containing DSN password + SQL params
        db_error = OperationalError(
            "SELECT * FROM conversation_turns",
            {"user_message": db_sql_msg_sentinel, "assistant_reply": db_sql_reply_sentinel},
            OSError(f"connection failed: postgresql://neondb_owner:{db_pass_sentinel}@ep-test.neon.tech/neondb"),
        )

        def _override_failing_repo() -> ConversationRepository:
            repository = create_autospec(ConversationRepository, instance=True)
            repository.get_turns.side_effect = db_error
            return repository

        monkeypatch.setitem(sqlite_api.dependency_overrides, get_conversation_repository, _override_failing_repo)
        with TestClient(sqlite_api) as client:
            db_err_resp = client.post(
                "/v1/chat",
                json={"msg": msg_sentinel, "model": "test-model", "conversation_id": str(uuid4())},
                headers={**make_auth_headers(), REQUEST_ID_HEADER: "priv-db-500"},
            )
            assert db_err_resp.status_code == 500
            assert db_err_resp.json() == {"detail": "Internal server error"}
            assert db_err_resp.headers[REQUEST_ID_HEADER] == "priv-db-500"

            metrics_text = client.get("/metrics").text

    # Verify structured unhandled_error log and metrics recorded
    entries = _format_records(caplog.records)
    unhandled = [entry for entry in entries if entry["event"] == "unhandled_error"]
    assert len(unhandled) == 1
    assert unhandled[0]["error_type"] == "OperationalError"
    assert unhandled[0]["error_category"] == "unhandled_error"
    assert unhandled[0]["status_code"] == 500
    assert unhandled[0]["request_id"] == "priv-db-500"
    assert 'paper_trail_errors_total{error_category="unhandled_error",method="POST",route="/v1/chat"} 1' in metrics_text

    # Collect EVERY observable output surface and assert ZERO sentinel leaks
    formatter = JsonFormatter()
    formatted_json_logs = "\n".join(formatter.format(record) for record in caplog.records)
    raw_record_dump = "\n".join(f"{record.getMessage()} {record.__dict__}" for record in caplog.records)
    metrics_snapshot_json = json.dumps(get_metrics_registry().snapshot())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 4  # ok chat + llm 503 + db 500 + GET /metrics
    span_dump = "\n".join(
        f"name={s.name} attrs={dict(s.attributes or {})} status={s.status.description} events={s.events}" for s in spans
    )
    for span in spans:
        assert span.status.description is None
        assert span.events == ()
        assert set((span.attributes or {}).keys()) <= {
            "request.id",
            "http.request.method",
            "url.path",
            "http.response.status_code",
            "error.type",
        }

    error_response_bodies = llm_err_resp.text + "\n" + db_err_resp.text

    for surface_name, surface_text in (
        ("caplog.text", caplog.text),
        ("raw_records", raw_record_dump),
        ("formatted_json_logs", formatted_json_logs),
        ("prometheus_metrics", metrics_text),
        ("metrics_snapshot", metrics_snapshot_json),
        ("error_response_bodies", error_response_bodies),
        ("otel_spans", span_dump),
    ):
        for sentinel in sentinels:
            assert sentinel not in surface_text, f"Leaked {sentinel!r} in {surface_name}"


@pytest.mark.anyio
async def test_middleware_handles_exception_after_response_started(caplog: pytest.LogCaptureFixture) -> None:
    registry = MetricsRegistry()

    async def _streaming_fail_app(scope: Scope, receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        raise RuntimeError("POST_START_SECRET_ERROR")

    middleware = ObservabilityMiddleware(_streaming_fail_app, registry=registry)
    sent: list[Message] = []

    async def _receive() -> Message:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def _send(message: Message) -> None:
        sent.append(message)

    scope: Scope = {"type": "http", "method": "GET", "path": "/stream", "headers": []}
    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        await middleware(scope, _receive, _send)

    assert len(sent) == 1  # No duplicate http.response.start sent
    assert "POST_START_SECRET_ERROR" not in caplog.text
    entries = _format_records(caplog.records)
    assert any(entry["event"] == "unhandled_error" and entry["error_type"] == "RuntimeError" for entry in entries)


def test_configure_observability_isolated_app() -> None:
    isolated_registry = MetricsRegistry()
    isolated_app = FastAPI()
    returned = configure_observability(isolated_app, registry=isolated_registry)
    assert returned is isolated_registry

    @isolated_app.get("/ping")
    async def ping() -> dict[str, bool]:
        return {"ok": True}

    with TestClient(isolated_app) as client:
        assert client.get("/ping").status_code == 200
        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        assert 'route="/ping"' in metrics_resp.text
