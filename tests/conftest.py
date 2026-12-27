from collections.abc import Iterator
from os import getenv
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from psycopg import connect, sql
from psycopg.conninfo import make_conninfo

from paper_trail.app import api
from paper_trail.config import get_settings
from paper_trail.conversations.repository import ConversationRepository
from paper_trail.dependencies import get_conversation_repository
from tests.sqlite_repository import SQLiteConversationRepository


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
            migration = Path(__file__).resolve().parents[1] / "migrations" / "001_conversation_turns.sql"
            with connect(test_url) as test_connection:
                test_connection.execute(migration.read_bytes())
            yield test_url
        finally:
            connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


@pytest.fixture
def sqlite_api(sqlite_repository: SQLiteConversationRepository, monkeypatch: pytest.MonkeyPatch) -> Iterator[FastAPI]:
    def get_sqlite_repository() -> ConversationRepository:
        return sqlite_repository

    monkeypatch.setenv("DATABASE_URL", "postgresql://unused")
    monkeypatch.setitem(api.dependency_overrides, get_conversation_repository, get_sqlite_repository)
    get_settings.cache_clear()
    try:
        yield api
    finally:
        get_settings.cache_clear()


@pytest.fixture
def api_client(sqlite_api: FastAPI) -> Iterator[TestClient]:
    with TestClient(sqlite_api) as client:
        yield client
