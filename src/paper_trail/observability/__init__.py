from fastapi import FastAPI
from fastapi.responses import PlainTextResponse

from paper_trail.observability.context import (
    MAX_REQUEST_ID_LENGTH,
    REQUEST_ID_HEADER,
    get_request_id,
    is_valid_request_id,
    normalize_request_id,
    reset_request_id,
    set_request_id,
)
from paper_trail.observability.logging import (
    ALLOWED_LOG_FIELDS,
    ALLOWED_SPAN_ATTRIBUTES,
    LOGGER_NAME,
    REDACTED,
    JsonFormatter,
    configure_logging,
    get_observability_logger,
    log_request_completed,
    log_structured_error,
    record_span_error,
    redact_sensitive_text,
    safe_span_attributes,
)
from paper_trail.observability.metrics import (
    DEFAULT_LATENCY_BUCKETS_MS,
    PROMETHEUS_CONTENT_TYPE,
    LatencyStats,
    MetricsRegistry,
    get_metrics_registry,
    normalize_route_path,
    reset_metrics,
)
from paper_trail.observability.middleware import (
    ObservabilityMiddleware,
    extract_request_metadata,
    resolve_route_label,
)


def configure_observability(app: FastAPI, *, registry: MetricsRegistry | None = None) -> MetricsRegistry:
    """Register observability middleware, structured JSON logging, and GET /metrics on a FastAPI app."""
    configure_logging()
    active_registry = registry if registry is not None else get_metrics_registry()
    app.add_middleware(ObservabilityMiddleware, registry=active_registry)

    @app.get(
        "/metrics",
        tags=["Observability"],
        summary="Prometheus metrics",
        response_class=PlainTextResponse,
    )
    async def metrics() -> PlainTextResponse:
        return PlainTextResponse(active_registry.render_prometheus(), media_type=PROMETHEUS_CONTENT_TYPE)

    return active_registry


__all__ = [
    "ALLOWED_LOG_FIELDS",
    "ALLOWED_SPAN_ATTRIBUTES",
    "DEFAULT_LATENCY_BUCKETS_MS",
    "LOGGER_NAME",
    "MAX_REQUEST_ID_LENGTH",
    "PROMETHEUS_CONTENT_TYPE",
    "REDACTED",
    "REQUEST_ID_HEADER",
    "JsonFormatter",
    "LatencyStats",
    "MetricsRegistry",
    "ObservabilityMiddleware",
    "configure_logging",
    "configure_observability",
    "extract_request_metadata",
    "get_metrics_registry",
    "get_observability_logger",
    "get_request_id",
    "is_valid_request_id",
    "log_request_completed",
    "log_structured_error",
    "normalize_request_id",
    "normalize_route_path",
    "record_span_error",
    "redact_sensitive_text",
    "reset_metrics",
    "reset_request_id",
    "resolve_route_label",
    "safe_span_attributes",
    "set_request_id",
]
