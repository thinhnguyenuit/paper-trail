import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from threading import Lock
from typing import Any

from paper_trail.observability.logging import redact_sensitive_text

PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"
DEFAULT_LATENCY_BUCKETS_MS: tuple[float, ...] = (
    5.0,
    10.0,
    25.0,
    50.0,
    100.0,
    250.0,
    500.0,
    1000.0,
    2500.0,
    5000.0,
    10000.0,
)

_UUID_SEGMENT_RE = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
_NUMERIC_SEGMENT_RE = re.compile(r"(?<=/)\d+(?=/|$)")


def normalize_route_path(path: str, route_template: str | None = None) -> str:
    """Normalize a route or URL path so raw UUIDs, numeric IDs, and secrets never become metric labels."""
    if route_template:
        return redact_sensitive_text(route_template)
    clean = path.split("?", 1)[0].strip()
    if not clean:
        return "/"
    clean = _UUID_SEGMENT_RE.sub("{uuid}", clean)
    clean = _NUMERIC_SEGMENT_RE.sub("{id}", clean)
    clean = redact_sensitive_text(clean)
    return clean if clean.startswith("/") else f"/{clean}"


def _escape_prometheus_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _format_labels(labels: Mapping[str, str]) -> str:
    parts = [f'{key}="{_escape_prometheus_label(value)}"' for key, value in sorted(labels.items())]
    return "{" + ",".join(parts) + "}"


@dataclass
class LatencyStats:
    """Latency summary and cumulative histogram counts in milliseconds."""

    buckets: tuple[float, ...] = DEFAULT_LATENCY_BUCKETS_MS
    count: int = 0
    sum_ms: float = 0.0
    min_ms: float = float("inf")
    max_ms: float = 0.0
    bucket_counts: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.bucket_counts:
            self.bucket_counts = [0] * (len(self.buckets) + 1)

    def observe(self, duration_ms: float) -> None:
        value = max(0.0, float(duration_ms))
        self.count += 1
        self.sum_ms += value
        self.min_ms = min(self.min_ms, value)
        self.max_ms = max(self.max_ms, value)
        for index, upper_bound in enumerate(self.buckets):
            if value <= upper_bound:
                self.bucket_counts[index] += 1
        self.bucket_counts[-1] += 1

    def to_dict(self) -> dict[str, Any]:
        bucket_map = {str(bound): count for bound, count in zip(self.buckets, self.bucket_counts, strict=False)}
        bucket_map["+Inf"] = self.bucket_counts[-1]
        return {
            "count": self.count,
            "sum_ms": round(self.sum_ms, 3),
            "min_ms": round(self.min_ms, 3),
            "max_ms": round(self.max_ms, 3),
            "buckets": bucket_map,
        }


class MetricsRegistry:
    """Thread-safe in-memory registry for request, failure, error-category, and latency metrics."""

    def __init__(self, *, latency_buckets_ms: tuple[float, ...] = DEFAULT_LATENCY_BUCKETS_MS) -> None:
        self._latency_buckets_ms = latency_buckets_ms
        self._lock = Lock()
        self._requests: dict[tuple[str, str, int], int] = {}
        self._failures: dict[tuple[str, str, str], int] = {}
        self._error_categories: dict[tuple[str, str, str], int] = {}
        self._latency: dict[tuple[str, str, int], LatencyStats] = {}

    def record_request(self, *, method: str, route: str, status_code: int, duration_ms: float) -> None:
        normalized_method = method.upper()
        normalized_route = normalize_route_path(route)
        key = (normalized_method, normalized_route, status_code)

        with self._lock:
            self._requests[key] = self._requests.get(key, 0) + 1
            if 400 <= status_code < 500:
                failure_key = (normalized_method, normalized_route, "4xx")
                self._failures[failure_key] = self._failures.get(failure_key, 0) + 1
            elif status_code >= 500:
                failure_key = (normalized_method, normalized_route, "5xx")
                self._failures[failure_key] = self._failures.get(failure_key, 0) + 1

            stats = self._latency.get(key)
            if stats is None:
                stats = LatencyStats(buckets=self._latency_buckets_ms)
                self._latency[key] = stats
            stats.observe(duration_ms)

    def record_error(self, *, method: str, route: str, error_category: str) -> None:
        normalized_method = method.upper()
        normalized_route = normalize_route_path(route)
        key = (normalized_method, normalized_route, redact_sensitive_text(error_category))

        with self._lock:
            self._error_categories[key] = self._error_categories.get(key, 0) + 1

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of all recorded metrics."""
        with self._lock:
            return {
                "requests": [
                    {"method": method, "route": route, "status_code": status_code, "count": count}
                    for (method, route, status_code), count in sorted(self._requests.items())
                ],
                "failures": [
                    {"method": method, "route": route, "status_class": status_class, "count": count}
                    for (method, route, status_class), count in sorted(self._failures.items())
                ],
                "error_categories": [
                    {"method": method, "route": route, "error_category": category, "count": count}
                    for (method, route, category), count in sorted(self._error_categories.items())
                ],
                "latency": [
                    {"method": method, "route": route, "status_code": status_code, **stats.to_dict()}
                    for (method, route, status_code), stats in sorted(self._latency.items())
                ],
            }

    def render_prometheus(self) -> str:
        """Render recorded metrics in Prometheus text exposition format."""
        lines: list[str] = [
            "# HELP paper_trail_http_requests_total Total HTTP requests handled by Paper Trail.",
            "# TYPE paper_trail_http_requests_total counter",
        ]
        with self._lock:
            for (method, route, status_code), count in sorted(self._requests.items()):
                labels = _format_labels({"method": method, "route": route, "status_code": str(status_code)})
                lines.append(f"paper_trail_http_requests_total{labels} {count}")

            lines.extend(
                [
                    "# HELP paper_trail_http_failures_total Total HTTP failure responses grouped by status class.",
                    "# TYPE paper_trail_http_failures_total counter",
                ]
            )
            for (method, route, status_class), count in sorted(self._failures.items()):
                labels = _format_labels({"method": method, "route": route, "status_class": status_class})
                lines.append(f"paper_trail_http_failures_total{labels} {count}")

            lines.extend(
                [
                    "# HELP paper_trail_errors_total Total categorized application errors.",
                    "# TYPE paper_trail_errors_total counter",
                ]
            )
            for (method, route, category), count in sorted(self._error_categories.items()):
                labels = _format_labels({"error_category": category, "method": method, "route": route})
                lines.append(f"paper_trail_errors_total{labels} {count}")

            lines.extend(
                [
                    "# HELP paper_trail_http_request_duration_ms HTTP request latency in milliseconds.",
                    "# TYPE paper_trail_http_request_duration_ms histogram",
                ]
            )
            for (method, route, status_code), stats in sorted(self._latency.items()):
                base_labels = {"method": method, "route": route, "status_code": str(status_code)}
                for bound, bucket_count in zip(stats.buckets, stats.bucket_counts, strict=False):
                    bucket_labels = _format_labels({**base_labels, "le": str(bound)})
                    lines.append(f"paper_trail_http_request_duration_ms_bucket{bucket_labels} {bucket_count}")
                inf_labels = _format_labels({**base_labels, "le": "+Inf"})
                lines.append(f"paper_trail_http_request_duration_ms_bucket{inf_labels} {stats.bucket_counts[-1]}")
                metric_labels = _format_labels(base_labels)
                lines.append(f"paper_trail_http_request_duration_ms_sum{metric_labels} {stats.sum_ms:.3f}")
                lines.append(f"paper_trail_http_request_duration_ms_count{metric_labels} {stats.count}")

        return "\n".join(lines) + "\n"

    def reset(self) -> None:
        """Clear all recorded metrics."""
        with self._lock:
            self._requests.clear()
            self._failures.clear()
            self._error_categories.clear()
            self._latency.clear()


_default_registry = MetricsRegistry()


def get_metrics_registry() -> MetricsRegistry:
    """Return the process-wide metrics registry."""
    return _default_registry


def reset_metrics() -> None:
    """Reset the process-wide metrics registry."""
    _default_registry.reset()
