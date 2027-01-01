class ResourceLimitError(Exception):
    """Base error raised when a request exceeds configured resource limits."""

    def __init__(self, detail: str, *, retry_after_seconds: int) -> None:
        super().__init__(detail)
        self.detail = detail
        self.retry_after_seconds = max(1, retry_after_seconds)


class UserQuotaExceeded(ResourceLimitError):
    """Raised when a user exceeds their per-window chat request quota."""

    def __init__(
        self,
        *,
        retry_after_seconds: int,
        detail: str = "User request quota exceeded; retry later",
    ) -> None:
        super().__init__(detail, retry_after_seconds=retry_after_seconds)


class InferenceCapacityExceeded(ResourceLimitError):
    """Raised when concurrent inference capacity remains saturated beyond the queue timeout."""

    def __init__(
        self,
        *,
        retry_after_seconds: int,
        detail: str = "Inference capacity saturated; retry later",
    ) -> None:
        super().__init__(detail, retry_after_seconds=retry_after_seconds)
