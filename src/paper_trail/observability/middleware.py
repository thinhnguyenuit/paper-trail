import time
from collections.abc import Mapping
from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse
from opentelemetry import trace
from opentelemetry.trace import StatusCode
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from paper_trail.observability.context import (
    REQUEST_ID_HEADER,
    normalize_request_id,
    reset_request_id,
    set_request_id,
)
from paper_trail.observability.logging import (
    log_request_completed,
    log_structured_error,
    safe_span_attributes,
)
from paper_trail.observability.metrics import (
    MetricsRegistry,
    get_metrics_registry,
    normalize_route_path,
)

TRACER_NAME = "paper_trail.observability"


def resolve_route_label(scope: Mapping[str, Any]) -> str:
    """Resolve a privacy-safe route template or normalized path from an ASGI scope."""
    route = scope.get("route")
    route_template = getattr(route, "path", None)
    raw_path = str(scope.get("path", ""))
    return normalize_route_path(raw_path, route_template if isinstance(route_template, str) else None)


def extract_request_metadata(request: Request) -> tuple[str, str]:
    """Safely extract (method, normalized_route) even for minimal synthetic Requests."""
    method = str(request.scope.get("method", "UNKNOWN")).upper()
    return method, resolve_route_label(request.scope)


class ObservabilityMiddleware:
    """ASGI middleware for request IDs, privacy-safe structured logging, tracing, and metrics."""

    def __init__(self, app: ASGIApp, *, registry: MetricsRegistry | None = None) -> None:
        self.app = app
        self._registry = registry if registry is not None else get_metrics_registry()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        inbound_request_id = Headers(scope=scope).get(REQUEST_ID_HEADER)
        request_id = normalize_request_id(inbound_request_id)
        token = set_request_id(request_id)
        method = str(scope.get("method", "UNKNOWN")).upper()
        initial_route = resolve_route_label(scope)
        start = time.perf_counter()
        status_code = 500
        response_started = False

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code, response_started
            if message["type"] == "http.response.start":
                response_started = True
                status_code = int(message["status"])
                headers = MutableHeaders(scope=message)
                headers[REQUEST_ID_HEADER] = request_id
            await send(message)

        tracer = trace.get_tracer(TRACER_NAME)
        try:
            with tracer.start_as_current_span(
                f"{method} {initial_route}",
                record_exception=False,
                set_status_on_exception=False,
            ) as span:
                span.set_attributes(
                    safe_span_attributes(
                        {
                            "request.id": request_id,
                            "http.request.method": method,
                            "url.path": initial_route,
                        }
                    )
                )
                try:
                    await self.app(scope, receive, send_wrapper)
                except Exception as exc:  # noqa: BLE001 - intentional top-level boundary to keep raw errors out of responses/logs
                    status_code = 500
                    route = resolve_route_label(scope)
                    duration_ms = (time.perf_counter() - start) * 1000
                    error_type = type(exc).__name__
                    error_category = "unhandled_error"

                    self._registry.record_error(method=method, route=route, error_category=error_category)
                    self._registry.record_request(
                        method=method,
                        route=route,
                        status_code=status_code,
                        duration_ms=duration_ms,
                    )
                    log_structured_error(
                        event="unhandled_error",
                        error_type=error_type,
                        error_category=error_category,
                        method=method,
                        path=route,
                        status_code=status_code,
                        duration_ms=duration_ms,
                        request_id=request_id,
                    )
                    log_request_completed(
                        method=method,
                        path=route,
                        status_code=status_code,
                        duration_ms=duration_ms,
                        request_id=request_id,
                        error_category=error_category,
                    )
                    span.update_name(f"{method} {route}")
                    span.set_attributes(
                        safe_span_attributes(
                            {
                                "request.id": request_id,
                                "http.request.method": method,
                                "url.path": route,
                                "http.response.status_code": status_code,
                                "error.type": error_type,
                            }
                        )
                    )
                    span.set_status(StatusCode.ERROR)

                    if not response_started:
                        response = JSONResponse(
                            {"detail": "Internal server error"},
                            status_code=500,
                            headers={REQUEST_ID_HEADER: request_id},
                        )
                        await response(scope, receive, send)
                else:
                    route = resolve_route_label(scope)
                    duration_ms = (time.perf_counter() - start) * 1000
                    self._registry.record_request(
                        method=method,
                        route=route,
                        status_code=status_code,
                        duration_ms=duration_ms,
                    )
                    log_request_completed(
                        method=method,
                        path=route,
                        status_code=status_code,
                        duration_ms=duration_ms,
                        request_id=request_id,
                    )
                    span.update_name(f"{method} {route}")
                    span.set_attributes(
                        safe_span_attributes(
                            {
                                "request.id": request_id,
                                "http.request.method": method,
                                "url.path": route,
                                "http.response.status_code": status_code,
                            }
                        )
                    )
                    if status_code >= 500:
                        span.set_status(StatusCode.ERROR)
        finally:
            reset_request_id(token)
