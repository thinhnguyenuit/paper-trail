import asyncio
import multiprocessing
import time
from collections.abc import AsyncGenerator, Iterator, MutableMapping
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from multiprocessing.queues import Queue
from multiprocessing.synchronize import Barrier, Lock
from os import getenv
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from psycopg import connect, sql
from psycopg.conninfo import make_conninfo
from pydantic import SecretStr, ValidationError

from paper_trail.config import Settings
from paper_trail.conversations.postgres_repository import PostgresConversationRepository
from paper_trail.conversations.repository import ConversationTurn
from paper_trail.db.engine import Database
from paper_trail.db.migrations import upgrade_database
from paper_trail.dependencies import get_ai_client, get_resource_limiter
from paper_trail.integrations.llm.exceptions import LLMUnavailable
from paper_trail.integrations.llm.schema import ChatMessage
from paper_trail.limits import (
    InferenceCapacityExceeded,
    InMemoryResourceLimiter,
    PostgresResourceLimiter,
    UserQuotaExceeded,
)
from tests.conftest import make_auth_headers


class _MutableClock:
    def __init__(self, initial: float) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _StubAIClient:
    def __init__(self, *, reply: str = "OK") -> None:
        self.reply = reply
        self.calls = 0

    async def chat(self, messages: list[ChatMessage], *, model: str) -> str:
        self.calls += 1
        return f"{self.reply} ({model}): {messages[-1]['content']}"


class _ControlledAIClient:
    """AI client that blocks in-flight calls until released by tests."""

    def __init__(self, *, fail_first: bool = False) -> None:
        self.in_flight = 0
        self.max_in_flight = 0
        self.started = 0
        self.fail_first = fail_first
        self.entered_two = asyncio.Event()
        self.release = asyncio.Event()

    async def chat(self, messages: list[ChatMessage], *, model: str) -> str:
        self.started += 1
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        if self.in_flight >= 2:
            self.entered_two.set()
        try:
            if self.fail_first and self.started == 1:
                raise LLMUnavailable("simulated provider outage")
            await self.release.wait()
            return f"Reply to {messages[-1]['content']}"
        finally:
            self.in_flight -= 1


@pytest.fixture
def isolated_postgres_url() -> Iterator[str]:
    database_url = getenv("TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("Set TEST_DATABASE_URL to a direct Postgres URL for Postgres resource control tests")

    schema = f"paper_trail_limits_{uuid4().hex}"
    with connect(database_url, autocommit=True) as connection:
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            schema_url = make_conninfo(database_url, options=f"-c search_path={schema}")
            upgrade_database(schema_url)
            yield schema_url
        finally:
            connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def _count_active_leases(database_url: str) -> int:
    with connect(database_url, autocommit=True) as connection:
        row = connection.execute("SELECT COUNT(*) FROM inference_leases").fetchone()
    assert row is not None
    return int(row[0])


# ---------------------------------------------------------------------------
# Configuration & Dependency Wiring
# ---------------------------------------------------------------------------


def test_resource_control_settings_validation() -> None:
    valid = Settings(
        database_url=SecretStr("postgresql://user:pass@localhost/db"),
        user_quota_requests=120,
        user_quota_window_seconds=30,
        max_concurrent_inferences=4,
        inference_queue_timeout_seconds=0.0,
        retry_after_seconds=10,
        inference_lease_ttl_seconds=90,
        _env_file=None,  # type: ignore[call-arg]
    )
    assert valid.user_quota_requests == 120
    assert valid.user_quota_window_seconds == 30
    assert valid.max_concurrent_inferences == 4
    assert valid.inference_queue_timeout_seconds == 0.0
    assert valid.retry_after_seconds == 10
    assert valid.inference_lease_ttl_seconds == 90

    limiter = get_resource_limiter(valid, Database(valid.database_url.get_secret_value()))
    assert isinstance(limiter, PostgresResourceLimiter)
    assert limiter.user_quota_requests == 120
    assert limiter.user_quota_window_seconds == 30
    assert limiter.max_concurrent_inferences == 4
    assert limiter.inference_queue_timeout_seconds == 0.0
    assert limiter.retry_after_seconds == 10
    assert limiter.inference_lease_ttl_seconds == 90


@pytest.mark.parametrize(
    "overrides",
    [
        {"user_quota_requests": 0},
        {"user_quota_requests": -1},
        {"user_quota_window_seconds": 0},
        {"max_concurrent_inferences": 0},
        {"inference_queue_timeout_seconds": -0.1},
        {"inference_queue_timeout_seconds": float("nan")},
        {"inference_queue_timeout_seconds": float("inf")},
        {"retry_after_seconds": 0},
        {"inference_lease_ttl_seconds": 0},
    ],
)
def test_resource_control_settings_reject_invalid_values(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        Settings(
            database_url=SecretStr("postgresql://user:pass@localhost/db"),
            _env_file=None,  # type: ignore[call-arg]
            **overrides,
        )


# ---------------------------------------------------------------------------
# InMemoryResourceLimiter Unit Tests
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_in_memory_per_user_quota_isolation_and_window_reset() -> None:
    clock = _MutableClock(1000.3)  # window [960, 1020), 19.7s remaining -> Retry-After: 20
    limiter = InMemoryResourceLimiter(
        user_quota_requests=2,
        user_quota_window_seconds=60,
        max_concurrent_inferences=4,
        wall_clock=clock,
    )

    async with limiter.acquire("user-a"):
        pass
    async with limiter.acquire("user-a"):
        pass

    with pytest.raises(UserQuotaExceeded) as exc_info:
        async with limiter.acquire("user-a"):
            pass
    assert exc_info.value.retry_after_seconds == 20

    # User B has an independent quota bucket in the same window.
    async with limiter.acquire("user-b"):
        pass

    # Near the window boundary, Retry-After clamps cleanly to 1 second.
    clock.now = 1019.95
    with pytest.raises(UserQuotaExceeded) as boundary_exc:
        async with limiter.acquire("user-a"):
            pass
    assert boundary_exc.value.retry_after_seconds == 1

    # Advancing into the next window resets User A's quota.
    clock.now = 1020.0
    async with limiter.acquire("user-a"):
        pass


@pytest.mark.anyio
async def test_in_memory_concurrency_queue_timeout_and_recovery() -> None:
    limiter = InMemoryResourceLimiter(
        user_quota_requests=20,
        max_concurrent_inferences=2,
        inference_queue_timeout_seconds=0.1,
        retry_after_seconds=7,
    )
    release_first = asyncio.Event()
    release_second = asyncio.Event()
    entered = asyncio.Event()
    active = 0

    async def hold_slot(owner: str, gate: asyncio.Event) -> None:
        nonlocal active
        async with limiter.acquire(owner):
            active += 1
            if active == 2:
                entered.set()
            await gate.wait()
            active -= 1

    first_task = asyncio.create_task(hold_slot("user-1", release_first))
    second_task = asyncio.create_task(hold_slot("user-2", release_second))
    await asyncio.wait_for(entered.wait(), timeout=2.0)

    # Third request waits up to ~0.1s and fails with InferenceCapacityExceeded.
    started = time.monotonic()
    with pytest.raises(InferenceCapacityExceeded) as exc_info:
        async with limiter.acquire("user-3"):
            pass
    elapsed = time.monotonic() - started
    assert elapsed >= 0.08
    assert exc_info.value.retry_after_seconds == 7

    # Fourth request queues and succeeds once a slot frees before the timeout.
    async def queued_caller() -> str:
        async with limiter.acquire("user-4"):
            return "acquired"

    queued_task = asyncio.create_task(queued_caller())
    await asyncio.sleep(0.02)
    release_first.set()
    assert await asyncio.wait_for(queued_task, timeout=2.0) == "acquired"

    release_second.set()
    await asyncio.gather(first_task, second_task)


@pytest.mark.anyio
async def test_in_memory_releases_slot_on_exception_and_supports_zero_timeout() -> None:
    limiter = InMemoryResourceLimiter(
        user_quota_requests=10,
        max_concurrent_inferences=1,
        inference_queue_timeout_seconds=0.0,
        retry_after_seconds=3,
    )

    with pytest.raises(RuntimeError, match="boom"):
        async with limiter.acquire("user-a"):
            raise RuntimeError("boom")

    # Slot was released despite the exception, so acquiring again succeeds.
    async with limiter.acquire("user-a"):
        # While held, zero timeout immediately rejects another caller.
        with pytest.raises(InferenceCapacityExceeded) as exc_info:
            async with limiter.acquire("user-b"):
                pass
        assert exc_info.value.retry_after_seconds == 3


# ---------------------------------------------------------------------------
# HTTP /v1/chat Integration Tests
# ---------------------------------------------------------------------------


def test_http_chat_enforces_per_user_quota_with_retry_after(
    sqlite_api: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = _MutableClock(1000.0)  # window [960, 1020) -> 20s remaining
    limiter = InMemoryResourceLimiter(
        user_quota_requests=2,
        user_quota_window_seconds=60,
        max_concurrent_inferences=4,
        wall_clock=clock,
    )
    stub_ai = _StubAIClient()
    monkeypatch.setitem(sqlite_api.dependency_overrides, get_ai_client, lambda: stub_ai)
    monkeypatch.setitem(sqlite_api.dependency_overrides, get_resource_limiter, lambda: limiter)

    with TestClient(sqlite_api) as client:
        for idx in range(2):
            ok = client.post(
                "/v1/chat",
                json={"msg": f"Question {idx}", "model": "test-model"},
                headers=make_auth_headers("user-a"),
            )
            assert ok.status_code == 200

        throttled = client.post(
            "/v1/chat",
            json={"msg": "Question 2", "model": "test-model"},
            headers=make_auth_headers("user-a"),
        )
        assert throttled.status_code == 429
        assert throttled.headers["Retry-After"] == "20"
        assert throttled.json() == {"detail": "User request quota exceeded; retry later"}

        # Different user succeeds concurrently in the same window.
        other_user = client.post(
            "/v1/chat",
            json={"msg": "Other user question", "model": "test-model"},
            headers=make_auth_headers("user-b"),
        )
        assert other_user.status_code == 200

        # Next quota window restores User A.
        clock.advance(20.0)
        recovered = client.post(
            "/v1/chat",
            json={"msg": "Next window", "model": "test-model"},
            headers=make_auth_headers("user-a"),
        )
        assert recovered.status_code == 200


@asynccontextmanager
async def _lifespan_async_client(app: FastAPI) -> AsyncGenerator[httpx.AsyncClient]:
    state: dict[str, Any] = {}
    startup_complete = asyncio.Event()
    shutdown_trigger = asyncio.Event()
    startup_failed: list[str] = []

    async def receive() -> dict[str, Any]:
        if not startup_complete.is_set():
            return {"type": "lifespan.startup"}
        await shutdown_trigger.wait()
        return {"type": "lifespan.shutdown"}

    async def send(message: MutableMapping[str, Any]) -> None:
        if message["type"] == "lifespan.startup.complete":
            startup_complete.set()
        elif message["type"] == "lifespan.startup.failed":
            startup_failed.append(str(message.get("message", "startup failed")))
            startup_complete.set()

    lifespan_task = asyncio.create_task(app({"type": "lifespan", "state": state}, receive, send))
    await startup_complete.wait()
    assert not startup_failed, startup_failed[0]

    async def stateful_app(scope: MutableMapping[str, Any], recv: Any, snd: Any) -> None:
        await app({**scope, "state": state.copy()}, recv, snd)

    transport = httpx.ASGITransport(app=stateful_app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            yield client
    finally:
        shutdown_trigger.set()
        await lifespan_task


@pytest.mark.anyio
async def test_http_chat_concurrent_inference_limit_queue_and_error_release(
    sqlite_api: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    ai_client = _ControlledAIClient()
    limiter = InMemoryResourceLimiter(
        user_quota_requests=20,
        max_concurrent_inferences=2,
        inference_queue_timeout_seconds=0.12,
        retry_after_seconds=9,
    )
    monkeypatch.setitem(sqlite_api.dependency_overrides, get_ai_client, lambda: ai_client)
    monkeypatch.setitem(sqlite_api.dependency_overrides, get_resource_limiter, lambda: limiter)

    async with _lifespan_async_client(sqlite_api) as client:
        req1 = asyncio.create_task(
            client.post("/v1/chat", json={"msg": "Slow 1", "model": "m"}, headers=make_auth_headers("u1"))
        )
        req2 = asyncio.create_task(
            client.post("/v1/chat", json={"msg": "Slow 2", "model": "m"}, headers=make_auth_headers("u2"))
        )
        await asyncio.wait_for(ai_client.entered_two.wait(), timeout=2.0)

        # 3rd concurrent request exceeds bounded queue time and receives 503 + Retry-After.
        req3 = await client.post("/v1/chat", json={"msg": "Overflow", "model": "m"}, headers=make_auth_headers("u3"))
        assert req3.status_code == 503
        assert req3.headers["Retry-After"] == "9"
        assert req3.json() == {"detail": "Inference capacity saturated; retry later"}

        # 4th concurrent request queues and succeeds when the in-flight calls release before timeout.
        req4 = asyncio.create_task(
            client.post("/v1/chat", json={"msg": "Queued", "model": "m"}, headers=make_auth_headers("u4"))
        )
        await asyncio.sleep(0.02)
        ai_client.release.set()

        r1, r2, r4 = await asyncio.gather(req1, req2, req4)
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert r4.status_code == 200
        assert ai_client.max_in_flight == 2


@pytest.mark.anyio
async def test_http_chat_releases_slot_when_llm_unavailable(
    sqlite_api: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    ai_client = _ControlledAIClient(fail_first=True)
    ai_client.release.set()
    limiter = InMemoryResourceLimiter(
        user_quota_requests=10,
        max_concurrent_inferences=1,
        inference_queue_timeout_seconds=0.05,
        retry_after_seconds=4,
    )
    monkeypatch.setitem(sqlite_api.dependency_overrides, get_ai_client, lambda: ai_client)
    monkeypatch.setitem(sqlite_api.dependency_overrides, get_resource_limiter, lambda: limiter)

    async with _lifespan_async_client(sqlite_api) as client:
        failed = await client.post("/v1/chat", json={"msg": "Fail once", "model": "m"}, headers=make_auth_headers("u1"))
        assert failed.status_code == 503
        assert failed.json() == {"detail": "Model unavailable"}

        # The single inference slot must be released after the failure.
        succeeded = await client.post(
            "/v1/chat", json={"msg": "Succeed next", "model": "m"}, headers=make_auth_headers("u2")
        )
        assert succeeded.status_code == 200


@pytest.mark.anyio
async def test_http_chat_concurrent_requests_enforce_per_user_quota_and_slots(
    sqlite_api: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub_ai = _StubAIClient()
    monkeypatch.setenv("USER_QUOTA_REQUESTS", "3")
    monkeypatch.setenv("USER_QUOTA_WINDOW_SECONDS", "60")
    monkeypatch.setenv("MAX_CONCURRENT_INFERENCES", "4")
    monkeypatch.setenv("INFERENCE_QUEUE_TIMEOUT_SECONDS", "1.0")
    monkeypatch.setitem(sqlite_api.dependency_overrides, get_ai_client, lambda: stub_ai)

    async with _lifespan_async_client(sqlite_api) as client:
        responses = await asyncio.gather(
            *(
                client.post(
                    "/v1/chat",
                    json={"msg": f"Burst {idx}", "model": "test-model"},
                    headers=make_auth_headers("burst-user"),
                )
                for idx in range(5)
            ),
            client.post(
                "/v1/chat",
                json={"msg": "Other user", "model": "test-model"},
                headers=make_auth_headers("calm-user"),
            ),
        )

    burst_responses = responses[:5]
    calm_response = responses[5]
    assert sum(response.status_code == 200 for response in burst_responses) == 3
    throttled = [response for response in burst_responses if response.status_code == 429]
    assert len(throttled) == 2
    assert all(int(response.headers["Retry-After"]) >= 1 for response in throttled)
    assert calm_response.status_code == 200


# ---------------------------------------------------------------------------
# PostgresResourceLimiter Single-Process & Stale Lease Tests
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_postgres_limiter_quota_isolation_and_window_reset(isolated_postgres_url: str) -> None:
    clock = _MutableClock(2000.2)  # window [1980, 2040) -> 39.8s remaining -> Retry-After: 40
    limiter = PostgresResourceLimiter(
        Database(isolated_postgres_url),
        user_quota_requests=2,
        user_quota_window_seconds=60,
        max_concurrent_inferences=4,
        wall_clock=clock,
    )

    async with limiter.acquire("pg-user-a"):
        pass
    async with limiter.acquire("pg-user-a"):
        pass

    with pytest.raises(UserQuotaExceeded) as exc_info:
        async with limiter.acquire("pg-user-a"):
            pass
    assert exc_info.value.retry_after_seconds == 40

    # Independent user succeeds in the same window.
    async with limiter.acquire("pg-user-b"):
        pass

    # Advancing into the next window resets pg-user-a's quota.
    clock.now = 2040.0
    async with limiter.acquire("pg-user-a"):
        pass
    assert _count_active_leases(isolated_postgres_url) == 0


@pytest.mark.anyio
async def test_postgres_limiter_concurrency_queue_error_release_and_stale_lease_reclamation(
    isolated_postgres_url: str,
) -> None:
    clock = _MutableClock(5000.0)
    limiter = PostgresResourceLimiter(
        Database(isolated_postgres_url),
        user_quota_requests=20,
        max_concurrent_inferences=2,
        inference_queue_timeout_seconds=0.15,
        retry_after_seconds=6,
        inference_lease_ttl_seconds=30,
        poll_interval_seconds=0.02,
        wall_clock=clock,
    )

    entered = asyncio.Event()
    release_first = asyncio.Event()
    release_second = asyncio.Event()
    active = 0

    async def hold(owner: str, gate: asyncio.Event) -> None:
        nonlocal active
        async with limiter.acquire(owner):
            active += 1
            if active == 2:
                entered.set()
            await gate.wait()
            active -= 1

    t1 = asyncio.create_task(hold("pg-u1", release_first))
    t2 = asyncio.create_task(hold("pg-u2", release_second))
    await asyncio.wait_for(entered.wait(), timeout=5.0)
    assert _count_active_leases(isolated_postgres_url) == 2

    # 3rd caller times out waiting for a lease and receives InferenceCapacityExceeded.
    with pytest.raises(InferenceCapacityExceeded) as exc_info:
        async with limiter.acquire("pg-u3"):
            pass
    assert exc_info.value.retry_after_seconds == 6

    # 4th caller queues and succeeds once a lease is released before timeout.
    async def queued() -> bool:
        async with limiter.acquire("pg-u4"):
            return True

    t4 = asyncio.create_task(queued())
    await asyncio.sleep(0.03)
    release_first.set()
    assert await asyncio.wait_for(t4, timeout=5.0) is True

    release_second.set()
    await asyncio.gather(t1, t2)
    assert _count_active_leases(isolated_postgres_url) == 0

    # Exception inside acquire() still cleans up its lease row.
    with pytest.raises(RuntimeError, match="inference failed"):
        async with limiter.acquire("pg-u5"):
            assert _count_active_leases(isolated_postgres_url) == 1
            raise RuntimeError("inference failed")
    assert _count_active_leases(isolated_postgres_url) == 0

    # Stale/expired leases left behind by a crashed worker are automatically reclaimed.
    expired_at = datetime.fromtimestamp(clock.now, tz=UTC) - timedelta(seconds=1)
    with connect(isolated_postgres_url, autocommit=True) as connection:
        for idx in range(2):
            connection.execute(
                "INSERT INTO inference_leases (lease_id, owner_id, expires_at) VALUES (%s, %s, %s)",
                (uuid4(), f"crashed-worker-{idx}", expired_at),
            )
    assert _count_active_leases(isolated_postgres_url) == 2

    async with limiter.acquire("pg-u6"):
        # Expired leases were deleted and replaced by only this active lease.
        assert _count_active_leases(isolated_postgres_url) == 1
    assert _count_active_leases(isolated_postgres_url) == 0


# ---------------------------------------------------------------------------
# Multi-Worker Concurrent Requests Tests (Real Separate OS Processes)
# ---------------------------------------------------------------------------


def _multi_worker_quota_entry(
    worker_id: int,
    database_url: str,
    barrier: Barrier,
    result_queue: Queue[dict[str, Any]],
) -> None:
    async def _run() -> dict[str, Any]:
        database = Database(database_url)
        limiter = PostgresResourceLimiter(
            database,
            user_quota_requests=5,
            user_quota_window_seconds=300,
            max_concurrent_inferences=8,
            inference_queue_timeout_seconds=1.0,
            retry_after_seconds=5,
            wall_clock=lambda: 10_000.0,
        )
        repository = PostgresConversationRepository(database, history_turn_limit=10)
        allowed = 0
        quota_rejected = 0
        retry_afters: list[int] = []
        saved_turns: list[tuple[str, str]] = []

        # Each worker tries 3 requests for the shared user plus 1 for its own isolated user.
        for attempt in range(3):
            try:
                async with limiter.acquire("shared-user"):
                    conversation_id = uuid4()
                    msg = f"w{worker_id}-shared-{attempt}"
                    reply = f"reply-{msg}"
                    assert await repository.append_turn(conversation_id, "shared-user", 0, msg, reply)
                    turns = await repository.get_turns(conversation_id, "shared-user")
                    assert turns == [ConversationTurn(0, msg, reply)]
                    allowed += 1
                    saved_turns.append((str(conversation_id), msg))
            except UserQuotaExceeded as exc:
                quota_rejected += 1
                retry_afters.append(exc.retry_after_seconds)

        isolated_owner = f"isolated-user-{worker_id}"
        async with limiter.acquire(isolated_owner):
            conv_id = uuid4()
            assert await repository.append_turn(conv_id, isolated_owner, 0, "hello", "world")
            isolated_ok = len(await repository.get_turns(conv_id, isolated_owner)) == 1

        return {
            "worker_id": worker_id,
            "allowed": allowed,
            "quota_rejected": quota_rejected,
            "retry_afters": retry_afters,
            "isolated_ok": isolated_ok,
            "saved_count": len(saved_turns),
        }

    barrier.wait(timeout=15.0)
    result_queue.put(asyncio.run(_run()))


def _multi_worker_concurrency_entry(
    worker_id: int,
    database_url: str,
    barrier: Barrier,
    in_flight_counter: Any,
    peak_counter: Any,
    counter_lock: Lock,
    result_queue: Queue[dict[str, Any]],
) -> None:
    async def _run() -> dict[str, Any]:
        database = Database(database_url)
        limiter = PostgresResourceLimiter(
            database,
            user_quota_requests=50,
            user_quota_window_seconds=300,
            max_concurrent_inferences=2,
            inference_queue_timeout_seconds=0.12,
            retry_after_seconds=4,
            poll_interval_seconds=0.015,
        )
        repository = PostgresConversationRepository(database, history_turn_limit=10)
        owner = f"concurrent-user-{worker_id}"

        try:
            async with limiter.acquire(owner):
                with counter_lock:
                    in_flight_counter.value += 1
                    peak_counter.value = max(peak_counter.value, in_flight_counter.value)
                try:
                    # Exercise Postgres reads/writes while inference capacity is saturated.
                    conversation_id = uuid4()
                    assert await repository.append_turn(conversation_id, owner, 0, f"q-{worker_id}", f"a-{worker_id}")
                    await asyncio.sleep(0.30)
                    turns = await repository.get_turns(conversation_id, owner)
                    assert turns == [ConversationTurn(0, f"q-{worker_id}", f"a-{worker_id}")]
                    return {"worker_id": worker_id, "status": "ok", "conversation_id": str(conversation_id)}
                finally:
                    with counter_lock:
                        in_flight_counter.value -= 1
        except InferenceCapacityExceeded as exc:
            return {"worker_id": worker_id, "status": "saturated", "retry_after": exc.retry_after_seconds}

    barrier.wait(timeout=15.0)
    result_queue.put(asyncio.run(_run()))


def test_postgres_multi_worker_shared_quota_and_conversation_persistence(isolated_postgres_url: str) -> None:
    ctx = multiprocessing.get_context("spawn")
    worker_count = 4
    barrier = ctx.Barrier(worker_count)
    result_queue: Queue[dict[str, Any]] = ctx.Queue()

    processes = [
        ctx.Process(
            target=_multi_worker_quota_entry,
            args=(worker_id, isolated_postgres_url, barrier, result_queue),
        )
        for worker_id in range(worker_count)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=30.0)
        assert process.exitcode == 0

    results = [result_queue.get(timeout=5.0) for _ in range(worker_count)]
    total_allowed = sum(item["allowed"] for item in results)
    total_rejected = sum(item["quota_rejected"] for item in results)
    assert total_allowed == 5
    assert total_rejected == (worker_count * 3) - 5
    assert all(item["isolated_ok"] for item in results)
    assert all(retry >= 1 for item in results for retry in item["retry_afters"])
    assert _count_active_leases(isolated_postgres_url) == 0


def test_postgres_multi_worker_concurrent_inference_limit_and_db_concurrency(isolated_postgres_url: str) -> None:
    ctx = multiprocessing.get_context("spawn")
    worker_count = 4
    barrier = ctx.Barrier(worker_count)
    in_flight_counter = ctx.Value("i", 0)
    peak_counter = ctx.Value("i", 0)
    counter_lock = ctx.Lock()
    result_queue: Queue[dict[str, Any]] = ctx.Queue()

    processes = [
        ctx.Process(
            target=_multi_worker_concurrency_entry,
            args=(
                worker_id,
                isolated_postgres_url,
                barrier,
                in_flight_counter,
                peak_counter,
                counter_lock,
                result_queue,
            ),
        )
        for worker_id in range(worker_count)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=30.0)
        assert process.exitcode == 0

    results = [result_queue.get(timeout=5.0) for _ in range(worker_count)]
    succeeded = [item for item in results if item["status"] == "ok"]
    saturated = [item for item in results if item["status"] == "saturated"]

    assert len(succeeded) == 2
    assert len(saturated) == 2
    assert all(item["retry_after"] == 4 for item in saturated)
    assert peak_counter.value == 2
    assert in_flight_counter.value == 0
    assert _count_active_leases(isolated_postgres_url) == 0

    # Verify every successful worker's conversation turn was durably persisted.
    repository = PostgresConversationRepository(Database(isolated_postgres_url), history_turn_limit=10)
    for item in succeeded:
        turns = asyncio.run(repository.get_turns(UUID(item["conversation_id"]), f"concurrent-user-{item['worker_id']}"))
        assert len(turns) == 1
