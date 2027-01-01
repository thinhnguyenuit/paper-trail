import asyncio
import math
import time
from collections.abc import AsyncGenerator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Protocol
from uuid import UUID, uuid4

from psycopg import AsyncConnection

from paper_trail.limits.exceptions import InferenceCapacityExceeded, UserQuotaExceeded

# Fixed 32-bit advisory lock namespace paired with hashtext(current_schema()) so
# transaction-scoped locks serialize slot acquisition within a single schema while
# staying fully compatible with Neon PgBouncer transaction pooling.
_INFERENCE_LEASE_LOCK_ID = 0x5054_4C53
_DEFAULT_POLL_INTERVAL_SECONDS = 0.025


def _window_bucket(now: float, window_seconds: int) -> tuple[int, int]:
    """Return the fixed-window start epoch (seconds) and remaining seconds clamped to >= 1."""
    window_start = (math.floor(now) // window_seconds) * window_seconds
    window_end = window_start + window_seconds
    remaining = math.ceil(window_end - now)
    return window_start, max(1, remaining)


class ResourceLimiter(Protocol):
    """Coordinates per-user request quotas and bounded concurrent inference slots."""

    def acquire(self, owner_id: str) -> AbstractAsyncContextManager[None]: ...


class InMemoryResourceLimiter:
    """Single-process resource limiter backed by per-user fixed windows and an asyncio.Semaphore."""

    def __init__(
        self,
        *,
        user_quota_requests: int = 60,
        user_quota_window_seconds: int = 60,
        max_concurrent_inferences: int = 8,
        inference_queue_timeout_seconds: float = 5.0,
        retry_after_seconds: int = 5,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self.user_quota_requests = user_quota_requests
        self.user_quota_window_seconds = user_quota_window_seconds
        self.max_concurrent_inferences = max_concurrent_inferences
        self.inference_queue_timeout_seconds = inference_queue_timeout_seconds
        self.retry_after_seconds = retry_after_seconds
        self._wall_clock = wall_clock
        self._quota_counts: dict[str, tuple[int, int]] = {}
        self._semaphore = asyncio.Semaphore(max_concurrent_inferences)

    def _consume_quota(self, owner_id: str) -> None:
        window_start, retry_after = _window_bucket(self._wall_clock(), self.user_quota_window_seconds)
        current = self._quota_counts.get(owner_id)
        count = 0 if current is None or current[0] != window_start else current[1]
        if count >= self.user_quota_requests:
            raise UserQuotaExceeded(retry_after_seconds=retry_after)
        self._quota_counts[owner_id] = (window_start, count + 1)

    @asynccontextmanager
    async def acquire(self, owner_id: str) -> AsyncGenerator[None]:
        # Enforce per-user quota before waiting for an inference slot so quota-exhausted
        # callers fail fast with 429 instead of occupying queue wait capacity.
        self._consume_quota(owner_id)
        try:
            async with asyncio.timeout(self.inference_queue_timeout_seconds):
                await self._semaphore.acquire()
        except TimeoutError as exc:
            raise InferenceCapacityExceeded(retry_after_seconds=self.retry_after_seconds) from exc
        try:
            yield
        finally:
            self._semaphore.release()


class PostgresResourceLimiter:
    """Multi-worker resource limiter coordinated through Postgres quota windows and leases.

    Uses only short-lived connections and transaction-scoped advisory locks
    (``pg_advisory_xact_lock``) so it operates safely behind Neon PgBouncer
    transaction pooling and never holds a database connection open while an
    upstream LLM inference is in flight.
    """

    def __init__(
        self,
        database_url: str,
        *,
        user_quota_requests: int = 60,
        user_quota_window_seconds: int = 60,
        max_concurrent_inferences: int = 8,
        inference_queue_timeout_seconds: float = 5.0,
        retry_after_seconds: int = 5,
        inference_lease_ttl_seconds: int = 120,
        poll_interval_seconds: float = _DEFAULT_POLL_INTERVAL_SECONDS,
        wall_clock: Callable[[], float] = time.time,
        monotonic_clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.database_url = database_url
        self.user_quota_requests = user_quota_requests
        self.user_quota_window_seconds = user_quota_window_seconds
        self.max_concurrent_inferences = max_concurrent_inferences
        self.inference_queue_timeout_seconds = inference_queue_timeout_seconds
        self.retry_after_seconds = retry_after_seconds
        self.inference_lease_ttl_seconds = inference_lease_ttl_seconds
        self.poll_interval_seconds = poll_interval_seconds
        self._wall_clock = wall_clock
        self._monotonic_clock = monotonic_clock

    async def _consume_quota(self, owner_id: str) -> None:
        window_start, retry_after = _window_bucket(self._wall_clock(), self.user_quota_window_seconds)
        async with await AsyncConnection.connect(self.database_url, autocommit=True) as connection:
            cursor = await connection.execute(
                """
                INSERT INTO user_quota_windows (owner_id, window_start, request_count)
                VALUES (%s, %s, 1)
                ON CONFLICT (owner_id, window_start) DO UPDATE
                    SET request_count = user_quota_windows.request_count + 1
                    WHERE user_quota_windows.request_count < %s
                RETURNING request_count
                """,
                (owner_id, window_start, self.user_quota_requests),
            )
            if cursor.rowcount != 1:
                raise UserQuotaExceeded(retry_after_seconds=retry_after)

    async def _try_acquire_lease(self, owner_id: str) -> UUID | None:
        lease_id = uuid4()
        now = datetime.fromtimestamp(self._wall_clock(), tz=UTC)
        expires_at = now + timedelta(seconds=self.inference_lease_ttl_seconds)
        async with (
            await AsyncConnection.connect(self.database_url) as connection,
            connection.transaction(),
        ):
            await connection.execute(
                "SELECT pg_advisory_xact_lock(hashtext(current_schema()), %s)",
                (_INFERENCE_LEASE_LOCK_ID,),
            )
            await connection.execute(
                "DELETE FROM inference_leases WHERE expires_at <= %s",
                (now,),
            )
            cursor = await connection.execute(
                """
                INSERT INTO inference_leases (lease_id, owner_id, expires_at)
                SELECT %s, %s, %s
                WHERE (SELECT COUNT(*) FROM inference_leases) < %s
                """,
                (lease_id, owner_id, expires_at, self.max_concurrent_inferences),
            )
            if cursor.rowcount == 1:
                return lease_id
        return None

    async def _acquire_lease(self, owner_id: str) -> UUID:
        deadline = self._monotonic_clock() + self.inference_queue_timeout_seconds
        while True:
            lease_id = await self._try_acquire_lease(owner_id)
            if lease_id is not None:
                return lease_id
            remaining = deadline - self._monotonic_clock()
            if remaining <= 0:
                raise InferenceCapacityExceeded(retry_after_seconds=self.retry_after_seconds)
            await asyncio.sleep(min(self.poll_interval_seconds, remaining))

    async def _release_lease(self, lease_id: UUID) -> None:
        async with await AsyncConnection.connect(self.database_url, autocommit=True) as connection:
            await connection.execute(
                "DELETE FROM inference_leases WHERE lease_id = %s",
                (lease_id,),
            )

    @asynccontextmanager
    async def acquire(self, owner_id: str) -> AsyncGenerator[None]:
        # Enforce per-user quota before waiting for a shared inference lease so
        # quota-exhausted users fail fast with 429 and cannot consume queue capacity.
        await self._consume_quota(owner_id)
        lease_id = await self._acquire_lease(owner_id)
        try:
            yield
        finally:
            await self._release_lease(lease_id)
