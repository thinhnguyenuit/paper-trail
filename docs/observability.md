# Privacy-Safe Observability

Paper Trail includes built-in request correlation, structured JSON logging, Prometheus metrics, and OpenTelemetry tracing designed so financial conversation content and credentials never leak into telemetry.

## Request IDs (`X-Request-ID`)

- Every HTTP request is assigned a request ID stored in a `ContextVar` (`paper_trail.observability.get_request_id()`).
- Inbound `X-Request-ID` headers are accepted only when they match `^[A-Za-z0-9_-]{1,64}$`.
- Missing or invalid headers are replaced with a newly generated UUIDv4.
- `ObservabilityMiddleware` echoes `X-Request-ID` on every response, including `4xx` validation/client errors, `502`/`503`/`504` LLM failures, and unhandled `500` responses.

## Structured JSON Logging

Observability logs are emitted on the `paper_trail.observability` logger using `JsonFormatter`, which outputs compact JSON restricted strictly to an allowlist of safe fields:

| Field | Type | Description |
| --- | --- | --- |
| `timestamp` | `string` (ISO-8601 UTC) | Event timestamp |
| `level` | `string` | Log level (`INFO`, `WARNING`, `ERROR`) |
| `event` | `string` | Safe event identifier (`request_completed`, `llm_error`, `unhandled_error`) |
| `request_id` | `string` | Correlated request ID |
| `method` | `string` | HTTP method |
| `path` | `string` | Normalized route template or path (no query strings or raw UUIDs) |
| `status_code` | `integer` | HTTP response status code |
| `duration_ms` | `number` | Request latency in milliseconds |
| `error_type` | `string` | Exception class name only (never `str(exc)`) |
| `error_category` | `string` | Coarse failure bucket (`llm_timeout`, `llm_unavailable`, `llm_invalid_response`, `unhandled_error`) |

Any extra attributes outside this allowlist, exception messages, and tracebacks are dropped by `JsonFormatter`.

## Metrics (`GET /metrics`)

`configure_observability(api)` exposes `GET /metrics` in Prometheus text exposition format (`text/plain; version=0.0.4; charset=utf-8`):

- `paper_trail_http_requests_total{method,route,status_code}` — total HTTP requests.
- `paper_trail_http_failures_total{method,route,status_class}` — `4xx` and `5xx` response totals.
- `paper_trail_errors_total{error_category,method,route}` — categorized LLM and unhandled errors.
- `paper_trail_http_request_duration_ms_{bucket,sum,count}` — latency histogram in milliseconds (`5` ms to `10000` ms + `+Inf`).

Route labels use FastAPI route templates whenever available and replace raw UUID and numeric path segments with `{uuid}` / `{id}` to prevent high-cardinality or sensitive path labels.

## OpenTelemetry Tracing

`ObservabilityMiddleware` starts an OpenTelemetry span per HTTP request with `record_exception=False` and `set_status_on_exception=False`. Only allowlisted attributes are attached via `safe_span_attributes`:

- `request.id`
- `http.request.method`
- `url.path`
- `http.response.status_code`
- `error.type`

Error spans set `StatusCode.ERROR` with an empty description and never record exception events or stack traces.

## Privacy Redaction Guarantees

Paper Trail enforces defense-in-depth across logs, error responses, metrics, and traces:

1. **No sensitive payloads logged or traced**: request/response bodies (`msg`, `reply`), SQL statements/parameters, `PROVIDER_KEY`, `DATABASE_URL`, `Authorization` headers, raw provider error bodies, and raw Postgres/driver error text are never passed to loggers, spans, or `500` responses.
2. **Unhandled exception boundary**: unexpected exceptions (including database driver errors) return a generic `500` JSON body (`{"detail": "Internal server error"}`) with `X-Request-ID` and log only `error_type` and `error_category`.
3. **Redaction safeguard**: `redact_sensitive_text` strips `Authorization` / `Bearer` / `Basic` tokens, URL userinfo credentials (`postgresql://user:pass@host`), `password`/`api_key`/`provider_key`/`database_url`/`token`/`secret` key-value pairs, and `sk-...` API keys from any diagnostic metadata string.
