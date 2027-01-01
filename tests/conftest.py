from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from os import getenv
from pathlib import Path
from typing import Any
from uuid import uuid4

import jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from psycopg import connect, sql
from psycopg.conninfo import make_conninfo
from pydantic import SecretStr

from paper_trail.app import api
from paper_trail.config import Settings, get_settings
from paper_trail.conversations.repository import ConversationRepository
from paper_trail.db.engine import Database
from paper_trail.db.migrations import upgrade_database
from paper_trail.dependencies import SettingsDep, get_conversation_repository, get_resource_limiter
from paper_trail.limits.controller import InMemoryResourceLimiter, ResourceLimiter
from tests.sqlite_repository import SQLiteConversationRepository

TEST_JWT_SECRET = "paper-trail-test-jwt-secret-key-32-bytes"


def make_jwt(
    subject: str | None = "user-a",
    *,
    secret: str | bytes = TEST_JWT_SECRET,
    algorithm: str = "HS256",
    expires_in_seconds: int | None = 300,
    issuer: str | None = None,
    audience: str | None = None,
    extra_claims: dict[str, Any] | None = None,
    headers: dict[str, Any] | None = None,
) -> str:
    payload: dict[str, Any] = {}
    if subject is not None:
        payload["sub"] = subject
    if expires_in_seconds is not None:
        payload["exp"] = int((datetime.now(UTC) + timedelta(seconds=expires_in_seconds)).timestamp())
    if issuer is not None:
        payload["iss"] = issuer
    if audience is not None:
        payload["aud"] = audience
    if extra_claims:
        payload.update(extra_claims)
    return jwt.encode(payload, secret, algorithm=algorithm, headers=headers)


def make_auth_headers(subject: str = "user-a", **kwargs: Any) -> dict[str, str]:
    return {"Authorization": f"Bearer {make_jwt(subject=subject, **kwargs)}"}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def sqlite_repository(tmp_path: Path) -> SQLiteConversationRepository:
    return SQLiteConversationRepository(tmp_path / "conversations.sqlite3", history_turn_limit=2)


@pytest.fixture(scope="session")
def postgres_url() -> Iterator[str]:
    database_url = getenv("TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("Set TEST_DATABASE_URL to a direct Postgres URL for conversation tests")

    schema = f"paper_trail_test_{uuid4().hex}"
    with connect(database_url, autocommit=True) as connection:
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            test_url = make_conninfo(database_url, options=f"-c search_path={schema}")
            upgrade_database(test_url)
            yield test_url
        finally:
            connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


@pytest.fixture(params=["sqlite", "postgres"])
async def repository(
    request: pytest.FixtureRequest, sqlite_repository: SQLiteConversationRepository
) -> ConversationRepository:
    if request.param == "postgres":
        url = request.getfixturevalue("postgres_url")
        settings = Settings(database_url=SecretStr(url), history_turn_limit=2)
        return await get_conversation_repository(settings, Database(settings.database_url.get_secret_value()))
    return sqlite_repository


@pytest.fixture
def sqlite_api(sqlite_repository: SQLiteConversationRepository, monkeypatch: pytest.MonkeyPatch) -> Iterator[FastAPI]:
    def get_sqlite_repository() -> ConversationRepository:
        return sqlite_repository

    def get_in_memory_resource_limiter(settings: SettingsDep) -> ResourceLimiter:
        return InMemoryResourceLimiter(
            user_quota_requests=settings.user_quota_requests,
            user_quota_window_seconds=settings.user_quota_window_seconds,
            max_concurrent_inferences=settings.max_concurrent_inferences,
            inference_queue_timeout_seconds=settings.inference_queue_timeout_seconds,
            retry_after_seconds=settings.retry_after_seconds,
        )

    monkeypatch.setenv("DATABASE_URL", "postgresql://unused")
    monkeypatch.setenv("AUTH_JWT_SECRET", TEST_JWT_SECRET)
    monkeypatch.delenv("AUTH_JWKS_URL", raising=False)
    monkeypatch.delenv("AUTH_ISSUER", raising=False)
    monkeypatch.delenv("AUTH_AUDIENCE", raising=False)
    monkeypatch.delenv("AUTH_ALGORITHMS", raising=False)
    monkeypatch.setitem(api.dependency_overrides, get_conversation_repository, get_sqlite_repository)
    monkeypatch.setitem(api.dependency_overrides, get_resource_limiter, get_in_memory_resource_limiter)
    get_settings.cache_clear()
    try:
        yield api
    finally:
        get_settings.cache_clear()


@pytest.fixture
def api_client(sqlite_api: FastAPI) -> Iterator[TestClient]:
    with TestClient(sqlite_api) as client:
        yield client
