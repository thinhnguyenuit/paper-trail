import asyncio
import math
import time
from collections.abc import Awaitable, Callable
from functools import lru_cache
from typing import Literal, Protocol

import httpx
import psycopg
from psycopg import AsyncConnection
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ReadinessSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,
    )

    readiness_timeout_seconds: float = Field(default=2.0, gt=0, allow_inf_nan=False)


@lru_cache
def get_readiness_settings() -> ReadinessSettings:
    return ReadinessSettings()


class DependencyCheck(BaseModel):
    status: Literal["ok", "unavailable"]
    latency_ms: float = Field(ge=0)


class ReadinessResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    checks: dict[str, DependencyCheck]


type DependencyProbe = Callable[[], Awaitable[DependencyCheck]]


class ReadinessChecker(Protocol):
    async def __call__(self) -> ReadinessResponse: ...


async def check_storage(database_url: str, timeout_seconds: float) -> DependencyCheck:
    """Verify Postgres reachability with a bounded SELECT 1 probe.

    Returns only health status and elapsed latency without leaking connection
    strings or raw database error details.
    """
    start = time.monotonic()

    async def _probe() -> None:
        async with await AsyncConnection.connect(
            database_url,
            connect_timeout=max(1, math.ceil(timeout_seconds)),
            autocommit=True,
        ) as connection:
            await connection.execute("SELECT 1")

    try:
        await asyncio.wait_for(_probe(), timeout=timeout_seconds)
        status: Literal["ok", "unavailable"] = "ok"
    except psycopg.Error, OSError, ValueError:
        status = "unavailable"

    latency_ms = round((time.monotonic() - start) * 1000, 2)
    return DependencyCheck(status=status, latency_ms=latency_ms)


async def check_model_provider(
    provider_url: str,
    provider_key: str,
    timeout_seconds: float,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> DependencyCheck:
    """Verify model provider reachability with a bounded GET /models probe.

    Treats HTTP 2xx responses as healthy ("ok"). Non-2xx responses, network
    errors, and timeouts are reported as "unavailable" without leaking
    credentials or upstream response bodies.
    """
    start = time.monotonic()
    models_url = f"{provider_url.rstrip('/')}/models"

    async def _probe() -> bool:
        async with httpx.AsyncClient(timeout=timeout_seconds, transport=transport) as client:
            response = await client.get(
                models_url,
                headers={"Authorization": f"Bearer {provider_key}"},
            )
            return response.is_success

    try:
        ok = await asyncio.wait_for(_probe(), timeout=timeout_seconds)
        status: Literal["ok", "unavailable"] = "ok" if ok else "unavailable"
    except httpx.HTTPError, OSError, ValueError:
        status = "unavailable"

    latency_ms = round((time.monotonic() - start) * 1000, 2)
    return DependencyCheck(status=status, latency_ms=latency_ms)


async def run_readiness_checks(
    storage_check: DependencyProbe,
    model_check: DependencyProbe,
) -> ReadinessResponse:
    """Execute storage and model readiness probes concurrently."""
    storage_result, model_result = await asyncio.gather(storage_check(), model_check())
    overall_status: Literal["ready", "not_ready"] = (
        "ready" if storage_result.status == "ok" and model_result.status == "ok" else "not_ready"
    )
    return ReadinessResponse(
        status=overall_status,
        checks={
            "storage": storage_result,
            "model": model_result,
        },
    )


def create_readiness_checker(
    database_url: str,
    provider_url: str,
    provider_key: str,
    timeout_seconds: float,
) -> ReadinessChecker:
    async def _check() -> ReadinessResponse:
        return await run_readiness_checks(
            storage_check=lambda: check_storage(database_url, timeout_seconds),
            model_check=lambda: check_model_provider(provider_url, provider_key, timeout_seconds),
        )

    return _check
