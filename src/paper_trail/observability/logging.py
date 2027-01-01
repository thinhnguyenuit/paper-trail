import json
import logging
import re
from collections.abc import Mapping
from datetime import UTC, datetime

from opentelemetry import trace
from opentelemetry.trace import StatusCode

from paper_trail.observability.context import get_request_id

LOGGER_NAME = "paper_trail.observability"
REDACTED = "[REDACTED]"

ALLOWED_LOG_FIELDS: frozenset[str] = frozenset(
    {
        "timestamp",
        "level",
        "event",
        "request_id",
        "method",
        "path",
        "status_code",
        "duration_ms",
        "error_type",
        "error_category",
    }
)

ALLOWED_SPAN_ATTRIBUTES: frozenset[str] = frozenset(
    {
        "request.id",
        "http.request.method",
        "url.path",
        "http.response.status_code",
        "error.type",
    }
)

_OPTIONAL_LOG_FIELDS: tuple[str, ...] = (
    "method",
    "path",
    "status_code",
    "duration_ms",
    "error_type",
    "error_category",
)

_AUTH_HEADER_RE = re.compile(
    r"(?i)\b(authorization)\b(\s*[:=]\s*)(?:(?:bearer|basic)\s+)?(?:\"[^\"]*\"|'[^']*'|[^\s,;]+)"
)
_BEARER_OR_BASIC_RE = re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]+")
_URL_USERINFO_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^/\s@]+)@")
_SENSITIVE_KV_RE = re.compile(
    r"(?i)\b(password|passwd|pwd|api[_-]?key|provider[_-]?key|database[_-]?url|"
    r"access[_-]?token|refresh[_-]?token|token|secret)\b(\s*[:=]\s*)(?:\"[^\"]*\"|'[^']*'|[^\s,;]+)"
)
_API_KEY_PREFIX_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b")


def redact_sensitive_text(text: str) -> str:
    """Redact credentials, tokens, and URL userinfo from diagnostic text."""
    sanitized = _AUTH_HEADER_RE.sub(rf"\1\2{REDACTED}", text)
    sanitized = _BEARER_OR_BASIC_RE.sub(rf"\1 {REDACTED}", sanitized)
    sanitized = _URL_USERINFO_RE.sub(rf"\1{REDACTED}@", sanitized)
    sanitized = _SENSITIVE_KV_RE.sub(rf"\1\2{REDACTED}", sanitized)
    return _API_KEY_PREFIX_RE.sub(REDACTED, sanitized)


def safe_span_attributes(attributes: Mapping[str, object]) -> dict[str, str | int]:
    """Filter and sanitize span attributes to the privacy-safe allowlist."""
    safe: dict[str, str | int] = {}
    for key, value in attributes.items():
        if key not in ALLOWED_SPAN_ATTRIBUTES or value is None:
            continue
        if key == "http.response.status_code":
            if isinstance(value, int) and not isinstance(value, bool):
                safe[key] = value
            continue
        safe[key] = redact_sensitive_text(str(value))
    return safe


def record_span_error(*, error_type: str, status_code: int | None = None) -> None:
    """Attach privacy-safe error metadata to the active OpenTelemetry span without exception text."""
    span = trace.get_current_span()
    if not span.is_recording():
        return
    span.set_attributes(safe_span_attributes({"error.type": error_type, "http.response.status_code": status_code}))
    if status_code is None or status_code >= 500:
        span.set_status(StatusCode.ERROR)


class JsonFormatter(logging.Formatter):
    """Format log records as compact JSON restricted strictly to allowlisted safe fields."""

    def format(self, record: logging.LogRecord) -> str:
        raw_event = getattr(record, "event", None)
        event_text = str(raw_event) if raw_event is not None else record.getMessage()

        payload: dict[str, str | int | float] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "event": redact_sensitive_text(event_text),
        }

        request_id = getattr(record, "request_id", None)
        if request_id is None:
            request_id = get_request_id()
        if request_id is not None:
            payload["request_id"] = redact_sensitive_text(str(request_id))

        for field in _OPTIONAL_LOG_FIELDS:
            value = getattr(record, field, None)
            if value is None:
                continue
            if isinstance(value, str):
                payload[field] = redact_sensitive_text(value)
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                payload[field] = value

        return json.dumps(payload, separators=(",", ":"))


def get_observability_logger() -> logging.Logger:
    """Return the dedicated observability logger."""
    return logging.getLogger(LOGGER_NAME)


def configure_logging(logger: logging.Logger | None = None, level: int = logging.INFO) -> logging.Logger:
    """Attach a JsonFormatter handler to the observability logger if not already configured."""
    target = logger or get_observability_logger()
    target.setLevel(level)
    if not any(isinstance(handler.formatter, JsonFormatter) for handler in target.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        target.addHandler(handler)
    return target


def log_request_completed(
    *,
    method: str,
    path: str,
    status_code: int,
    duration_ms: float,
    request_id: str | None = None,
    error_category: str | None = None,
    logger: logging.Logger | None = None,
) -> None:
    """Emit a privacy-safe structured log record for a completed HTTP request."""
    target = logger or get_observability_logger()
    resolved_request_id = request_id if request_id is not None else get_request_id()
    level = logging.ERROR if status_code >= 500 else logging.WARNING if status_code >= 400 else logging.INFO

    extra: dict[str, object] = {
        "event": "request_completed",
        "method": method,
        "path": path,
        "status_code": status_code,
        "duration_ms": round(duration_ms, 3),
    }
    if resolved_request_id is not None:
        extra["request_id"] = resolved_request_id
    if error_category is not None:
        extra["error_category"] = error_category

    target.log(level, "request_completed", extra=extra)


def log_structured_error(
    *,
    error_type: str,
    error_category: str,
    event: str = "request_error",
    method: str | None = None,
    path: str | None = None,
    status_code: int | None = None,
    duration_ms: float | None = None,
    request_id: str | None = None,
    logger: logging.Logger | None = None,
) -> None:
    """Emit a privacy-safe structured error log without exception messages or tracebacks."""
    target = logger or get_observability_logger()
    resolved_request_id = request_id if request_id is not None else get_request_id()

    extra: dict[str, object] = {
        "event": event,
        "error_type": error_type,
        "error_category": error_category,
    }
    if resolved_request_id is not None:
        extra["request_id"] = resolved_request_id
    if method is not None:
        extra["method"] = method
    if path is not None:
        extra["path"] = path
    if status_code is not None:
        extra["status_code"] = status_code
    if duration_ms is not None:
        extra["duration_ms"] = round(duration_ms, 3)

    target.error(event, extra=extra)
