import asyncio
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from psycopg import connect
from pydantic import AnyHttpUrl, SecretStr, ValidationError

from paper_trail.app import api
from paper_trail.config import Settings, get_settings
from paper_trail.conversations.exceptions import ConversationNotFound
from paper_trail.conversations.postgres_repository import PostgresConversationRepository
from paper_trail.conversations.repository import ConversationRepository, ConversationTurn
from paper_trail.dependencies import get_ai_client, get_conversation_repository, get_deletion_targets
from paper_trail.integrations.llm.schema import ChatMessage
from paper_trail.protection import DataRetentionService, DeletionSummary
from tests.conftest import TEST_JWT_SECRET, make_auth_headers
from tests.sqlite_repository import SQLiteConversationRepository


class _StubAIClient:
    def __init__(self) -> None:
        self.calls: list[tuple[list[ChatMessage], str]] = []

    async def chat(self, messages: list[ChatMessage], *, model: str) -> str:
        self.calls.append((list(messages), model))
        return f"Reply #{len(self.calls)} to: {messages[-1]['content']}"


@dataclass
class _IndexedChunk:
    conversation_id: UUID
    owner_id: str
    content: str
    expires_at: datetime | None


class _FakeDocumentIndexTarget:
    """In-memory DeletionTarget simulating a future RAG document index."""

    def __init__(self) -> None:
        self.entries: list[_IndexedChunk] = []

    def add(
        self,
        conversation_id: UUID,
        owner_id: str,
        content: str,
        *,
        expires_at: datetime | None = None,
    ) -> None:
        self.entries.append(_IndexedChunk(conversation_id, owner_id, content, expires_at))

    async def delete_conversation_data(self, conversation_id: UUID, owner_id: str) -> int:
        before = len(self.entries)
        self.entries = [
            entry
            for entry in self.entries
            if not (entry.conversation_id == conversation_id and entry.owner_id == owner_id)
        ]
        return before - len(self.entries)

    async def delete_owner_data(self, owner_id: str) -> int:
        before = len(self.entries)
        self.entries = [entry for entry in self.entries if entry.owner_id != owner_id]
        return before - len(self.entries)

    async def purge_expired_data(self, now: datetime) -> int:
        before = len(self.entries)
        self.entries = [entry for entry in self.entries if entry.expires_at is None or entry.expires_at > now]
        return before - len(self.entries)


def _insert_legacy_unowned_turn(
    repository: ConversationRepository,
    conversation_id: UUID,
    turn_number: int = 0,
    user_message: str = "Legacy question",
    assistant_reply: str = "Legacy answer",
) -> None:
    if isinstance(repository, SQLiteConversationRepository):
        with closing(sqlite3.connect(repository.path)) as connection, connection:
            connection.execute(
                """
                INSERT INTO conversation_turns (conversation_id, turn_number, owner_id, user_message, assistant_reply)
                VALUES (?, ?, NULL, ?, ?)
                """,
                (str(conversation_id), turn_number, user_message, assistant_reply),
            )
        return
    if isinstance(repository, PostgresConversationRepository):
        with connect(repository.database_url, autocommit=True) as connection:
            connection.execute(
                """
                INSERT INTO conversation_turns (conversation_id, turn_number, owner_id, user_message, assistant_reply)
                VALUES (%s, %s, NULL, %s, %s)
                """,
                (conversation_id, turn_number, user_message.encode(), assistant_reply.encode()),
            )
        return
    raise AssertionError(f"Unsupported repository type: {type(repository)!r}")


def _set_turn_expires_at(
    repository: ConversationRepository,
    conversation_id: UUID,
    turn_number: int,
    expires_at: datetime | None,
) -> None:
    if isinstance(repository, SQLiteConversationRepository):
        formatted = expires_at.astimezone(UTC).isoformat(timespec="microseconds") if expires_at is not None else None
        with closing(sqlite3.connect(repository.path)) as connection, connection:
            connection.execute(
                """
                UPDATE conversation_turns
                SET expires_at = ?
                WHERE conversation_id = ? AND turn_number = ?
                """,
                (formatted, str(conversation_id), turn_number),
            )
        return
    if isinstance(repository, PostgresConversationRepository):
        with connect(repository.database_url, autocommit=True) as connection:
            connection.execute(
                """
                UPDATE conversation_turns
                SET expires_at = %s
                WHERE conversation_id = %s AND turn_number = %s
                """,
                (expires_at, conversation_id, turn_number),
            )
        return
    raise AssertionError(f"Unsupported repository type: {type(repository)!r}")


def _count_rows(repository: ConversationRepository, conversation_id: UUID) -> int:
    if isinstance(repository, SQLiteConversationRepository):
        with closing(sqlite3.connect(repository.path)) as connection:
            row = connection.execute(
                "SELECT COUNT(*) FROM conversation_turns WHERE conversation_id = ?",
                (str(conversation_id),),
            ).fetchone()
        return int(row[0])
    if isinstance(repository, PostgresConversationRepository):
        with connect(repository.database_url, autocommit=True) as connection:
            row = connection.execute(
                "SELECT COUNT(*) FROM conversation_turns WHERE conversation_id = %s",
                (conversation_id,),
            ).fetchone()
        assert row is not None
        return int(row[0])
    raise AssertionError(f"Unsupported repository type: {type(repository)!r}")


def test_approved_provider_hosts_and_https_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    for field in Settings.model_fields:
        monkeypatch.delenv(field.upper(), raising=False)

    # Defaults allow localhost and 127.0.0.1 over HTTP.
    local_default = Settings(
        database_url=SecretStr("postgresql://user:db-secret@localhost/db"),
        provider_url=AnyHttpUrl("http://localhost:11434/v1"),
        _env_file=None,  # type: ignore[call-arg]
    )
    assert local_default.approved_provider_hosts == ("localhost", "127.0.0.1")
    assert local_default.require_https_for_remote_providers is True
    assert local_default.message_retention_days == 30

    loopback_ipv4 = Settings(
        database_url=SecretStr("postgresql://unused"),
        provider_url=AnyHttpUrl("http://127.0.0.1:11434/v1"),
        _env_file=None,  # type: ignore[call-arg]
    )
    assert loopback_ipv4.provider_url.host == "127.0.0.1"

    # IPv6 loopback is allowed over HTTP once explicitly listed in approved_provider_hosts.
    loopback_ipv6 = Settings(
        database_url=SecretStr("postgresql://unused"),
        provider_url=AnyHttpUrl("http://[::1]:11434/v1"),
        approved_provider_hosts=("[::1]",),
        _env_file=None,  # type: ignore[call-arg]
    )
    assert loopback_ipv6.approved_provider_hosts == ("::1",)

    # Unapproved external host is rejected without echoing secrets.
    with pytest.raises(ValidationError) as unapproved_exc:
        Settings(
            database_url=SecretStr("postgresql://user:super-db-secret@localhost/db"),
            provider_url=AnyHttpUrl("https://unapproved.example.com/v1"),
            provider_key=SecretStr("super-provider-secret"),
            _env_file=None,  # type: ignore[call-arg]
        )
    assert "approved_provider_hosts" in str(unapproved_exc.value)
    assert "super-db-secret" not in str(unapproved_exc.value)
    assert "super-provider-secret" not in str(unapproved_exc.value)

    # Approved remote host over plain HTTP is rejected when require_https_for_remote_providers=True.
    with pytest.raises(ValidationError, match="https"):
        Settings(
            database_url=SecretStr("postgresql://unused"),
            provider_url=AnyHttpUrl("http://api.openai.com/v1"),
            approved_provider_hosts=("api.openai.com",),
            _env_file=None,  # type: ignore[call-arg]
        )

    # Approved remote host over HTTPS succeeds (case-insensitive normalization).
    remote_https = Settings(
        database_url=SecretStr("postgresql://unused"),
        provider_url=AnyHttpUrl("https://API.OpenAI.com/v1"),
        approved_provider_hosts=("  API.OpenAI.com ", "localhost", "api.openai.com"),
        _env_file=None,  # type: ignore[call-arg]
    )
    assert remote_https.approved_provider_hosts == ("api.openai.com", "localhost")

    # Approved remote host over HTTP is only allowed when explicitly opted out of HTTPS enforcement.
    remote_http_opt_out = Settings(
        database_url=SecretStr("postgresql://unused"),
        provider_url=AnyHttpUrl("http://internal-llm.corp.local/v1"),
        approved_provider_hosts=("internal-llm.corp.local",),
        require_https_for_remote_providers=False,
        _env_file=None,  # type: ignore[call-arg]
    )
    assert remote_http_opt_out.require_https_for_remote_providers is False

    # Comma-separated APPROVED_PROVIDER_HOSTS env var is parsed and normalized.
    monkeypatch.setenv("DATABASE_URL", "postgresql://unused")
    monkeypatch.setenv("APPROVED_PROVIDER_HOSTS", " api.openai.com , LocalHost , api.openai.com ")
    monkeypatch.setenv("PROVIDER_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("MESSAGE_RETENTION_DAYS", "90")
    from_csv_env = Settings(_env_file=None)  # type: ignore[call-arg]
    assert from_csv_env.approved_provider_hosts == ("api.openai.com", "localhost")
    assert from_csv_env.message_retention_days == 90

    # JSON array APPROVED_PROVIDER_HOSTS env var is also supported.
    monkeypatch.setenv("APPROVED_PROVIDER_HOSTS", '["api.openai.com", "127.0.0.1"]')
    from_json_env = Settings(_env_file=None)  # type: ignore[call-arg]
    assert from_json_env.approved_provider_hosts == ("api.openai.com", "127.0.0.1")


@pytest.mark.parametrize(
    "invalid_hosts",
    [
        "",
        "   ",
        "localhost, ",
        ",localhost",
        "[]",
        "[invalid-json",
        [],
        ("",),
        ("localhost", "  "),
        ["localhost", 123],
        123,
    ],
)
def test_invalid_approved_provider_hosts_rejected(invalid_hosts: object) -> None:
    with pytest.raises(ValidationError):
        Settings(
            database_url=SecretStr("postgresql://unused"),
            approved_provider_hosts=invalid_hosts,  # type: ignore[arg-type]
            _env_file=None,  # type: ignore[call-arg]
        )


@pytest.mark.parametrize("invalid_days", [0, -7, 3651])
def test_invalid_message_retention_days_rejected(invalid_days: int) -> None:
    with pytest.raises(ValidationError):
        Settings(
            database_url=SecretStr("postgresql://unused"),
            message_retention_days=invalid_days,
            _env_file=None,  # type: ignore[call-arg]
        )


@pytest.mark.anyio
async def test_repository_owner_scoped_deletion_and_legacy_protection(repository: ConversationRepository) -> None:
    owner_a = f"user-a-{uuid4().hex}"
    owner_b = f"user-b-{uuid4().hex}"
    conv_a1 = uuid4()
    conv_a2 = uuid4()
    conv_b = uuid4()
    legacy_id = uuid4()

    assert await repository.append_turn(conv_a1, owner_a, 0, "A1-0", "R-A1-0")
    assert await repository.append_turn(conv_a1, owner_a, 1, "A1-1", "R-A1-1")
    assert await repository.append_turn(conv_a2, owner_a, 0, "A2-0", "R-A2-0")
    assert await repository.append_turn(conv_b, owner_b, 0, "B-0", "R-B-0")
    _insert_legacy_unowned_turn(repository, legacy_id, 0, "Legacy Q", "Legacy A")

    # User B cannot delete User A's conversation or an unowned legacy conversation.
    assert await repository.delete_conversation(conv_a1, owner_b) == 0
    assert await repository.delete_conversation(legacy_id, owner_a) == 0
    assert await repository.delete_conversation(uuid4(), owner_a) == 0
    assert _count_rows(repository, conv_a1) == 2
    assert _count_rows(repository, legacy_id) == 1

    # User A deletes conv_a1; conv_a2, conv_b, and legacy remain untouched.
    assert await repository.delete_conversation(conv_a1, owner_a) == 2
    assert _count_rows(repository, conv_a1) == 0
    assert await repository.get_turns(conv_a1, owner_a) == []
    assert _count_rows(repository, conv_a2) == 1
    assert _count_rows(repository, conv_b) == 1
    assert _count_rows(repository, legacy_id) == 1

    # Full owner deletion removes remaining User A turns while leaving User B and legacy rows intact.
    assert await repository.delete_owner_conversations(owner_a) == 1
    assert _count_rows(repository, conv_a2) == 0
    assert await repository.get_turns(conv_b, owner_b) == [ConversationTurn(0, "B-0", "R-B-0")]
    assert _count_rows(repository, legacy_id) == 1


@pytest.mark.anyio
async def test_repository_expiration_excludes_reads_and_purges_expired_turns(
    repository: ConversationRepository,
) -> None:
    owner_a = f"exp-user-{uuid4().hex}"
    expired_conv = uuid4()
    soon_conv = uuid4()
    active_conv = uuid4()
    no_expiry_conv = uuid4()

    assert await repository.append_turn(expired_conv, owner_a, 0, "Old Q", "Old A")
    assert await repository.append_turn(soon_conv, owner_a, 0, "Soon Q", "Soon A")
    assert await repository.append_turn(active_conv, owner_a, 0, "Fresh Q", "Fresh A")
    assert await repository.append_turn(no_expiry_conv, owner_a, 0, "No expiry Q", "No expiry A")

    now = datetime.now(UTC)
    _set_turn_expires_at(repository, expired_conv, 0, now - timedelta(minutes=1))
    _set_turn_expires_at(repository, soon_conv, 0, now + timedelta(days=5))
    _set_turn_expires_at(repository, no_expiry_conv, 0, None)

    # Expired turns are immediately excluded from reads and cannot be continued even before purge runs.
    assert await repository.get_turns(expired_conv, owner_a) == []
    assert not await repository.append_turn(expired_conv, owner_a, 1, "Late follow-up", "Denied")
    assert _count_rows(repository, expired_conv) == 1

    # Active and NULL-expiry turns remain readable.
    assert await repository.get_turns(soon_conv, owner_a) == [ConversationTurn(0, "Soon Q", "Soon A")]
    assert await repository.get_turns(active_conv, owner_a) == [ConversationTurn(0, "Fresh Q", "Fresh A")]
    assert await repository.get_turns(no_expiry_conv, owner_a) == [ConversationTurn(0, "No expiry Q", "No expiry A")]

    # Purging permanently deletes expired rows while keeping active and NULL-expiry rows.
    purged = await repository.purge_expired_turns()
    assert purged == 1
    assert _count_rows(repository, expired_conv) == 0
    assert _count_rows(repository, soon_conv) == 1
    assert _count_rows(repository, active_conv) == 1
    assert _count_rows(repository, no_expiry_conv) == 1

    # Explicit naive UTC cutoff purges rows due before day 10 while preserving 30-day and NULL-expiry rows.
    future_naive = (now + timedelta(days=10)).replace(tzinfo=None)
    assert await repository.purge_expired_turns(now=future_naive) == 1
    assert _count_rows(repository, soon_conv) == 0
    assert _count_rows(repository, active_conv) == 1
    assert _count_rows(repository, no_expiry_conv) == 1

    # Calling purge again with an offset timezone when nothing is expired returns 0.
    offset_tz = timezone(timedelta(hours=7))
    assert await repository.purge_expired_turns(now=datetime.now(offset_tz)) == 0


@pytest.mark.anyio
async def test_retention_service_coordinates_repository_and_document_index_target(
    repository: ConversationRepository,
) -> None:
    index = _FakeDocumentIndexTarget()
    service = DataRetentionService(repository, extra_targets=(index,))

    now = datetime.now(UTC)
    owner_a = f"svc-user-a-{uuid4().hex}"
    owner_b = f"svc-user-b-{uuid4().hex}"
    conv_a1 = uuid4()
    conv_a2 = uuid4()
    conv_b = uuid4()
    index_only_conv = uuid4()

    assert await repository.append_turn(conv_a1, owner_a, 0, "A1 Q", "A1 A")
    assert await repository.append_turn(conv_a1, owner_a, 1, "A1 Q2", "A1 A2")
    assert await repository.append_turn(conv_a2, owner_a, 0, "A2 Q", "A2 A")
    assert await repository.append_turn(conv_b, owner_b, 0, "B Q", "B A")

    index.add(conv_a1, owner_a, "chunk-a1-1", expires_at=now + timedelta(days=30))
    index.add(conv_a1, owner_a, "chunk-a1-2", expires_at=now + timedelta(days=30))
    index.add(conv_a2, owner_a, "chunk-a2-1", expires_at=now - timedelta(hours=1))
    index.add(conv_b, owner_b, "chunk-b-1", expires_at=now + timedelta(days=30))
    index.add(index_only_conv, owner_a, "orphan-chunk", expires_at=now + timedelta(days=30))

    # Deleting conv_a1 removes both stored turns and registered index entries.
    summary = await service.delete_conversation(conv_a1, owner_a)
    assert summary == DeletionSummary(deleted_turns=2, deleted_index_entries=2)
    assert _count_rows(repository, conv_a1) == 0
    assert all(entry.conversation_id != conv_a1 for entry in index.entries)

    # Deleting a conversation that only has index entries still succeeds and cleans them up.
    orphan_summary = await service.delete_conversation(index_only_conv, owner_a)
    assert orphan_summary == DeletionSummary(deleted_turns=0, deleted_index_entries=1)

    # Deleting an unknown or foreign conversation raises ConversationNotFound without touching User B's data.
    with pytest.raises(ConversationNotFound):
        await service.delete_conversation(conv_b, owner_a)
    with pytest.raises(ConversationNotFound):
        await service.delete_conversation(uuid4(), owner_a)
    assert _count_rows(repository, conv_b) == 1
    assert any(entry.conversation_id == conv_b for entry in index.entries)

    # Scheduled purge removes both expired conversation turns and expired index entries.
    _set_turn_expires_at(repository, conv_a2, 0, now - timedelta(hours=1))
    purge_summary = await service.purge_expired(now=now.replace(tzinfo=None))
    assert purge_summary == DeletionSummary(deleted_turns=1, deleted_index_entries=1)
    assert _count_rows(repository, conv_a2) == 0
    assert all(entry.conversation_id != conv_a2 for entry in index.entries)

    # Default now=None purge works cleanly with nothing expired.
    assert await service.purge_expired() == DeletionSummary(deleted_turns=0, deleted_index_entries=0)

    # Full owner deletion deletes User B's turns and index entries together.
    owner_summary = await service.delete_owner_data(owner_b)
    assert owner_summary == DeletionSummary(deleted_turns=1, deleted_index_entries=1)
    assert _count_rows(repository, conv_b) == 0
    assert index.entries == []


def test_http_user_initiated_deletion_and_isolation_sqlite(
    sqlite_api: FastAPI,
    sqlite_repository: SQLiteConversationRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_ai = _StubAIClient()
    index = _FakeDocumentIndexTarget()
    monkeypatch.setitem(sqlite_api.dependency_overrides, get_ai_client, lambda: stub_ai)
    monkeypatch.setitem(sqlite_api.dependency_overrides, get_deletion_targets, lambda: (index,))

    legacy_id = uuid4()
    _insert_legacy_unowned_turn(sqlite_repository, legacy_id, 0, "Legacy Q", "Legacy A")

    headers_a = make_auth_headers("user-a")
    headers_b = make_auth_headers("user-b")

    with TestClient(sqlite_api) as client:
        # Unauthenticated requests are rejected with 401.
        assert client.delete(f"/v1/conversations/{uuid4()}").status_code == 401
        assert client.delete("/v1/conversations").status_code == 401

        # Create two conversations for User A and one for User B.
        a1 = client.post("/v1/chat", json={"msg": "A1 first", "model": "test-model"}, headers=headers_a)
        assert a1.status_code == 200
        a1_id = a1.json()["conversation_id"]
        assert (
            client.post(
                "/v1/chat",
                json={"msg": "A1 second", "model": "test-model", "conversation_id": a1_id},
                headers=headers_a,
            ).status_code
            == 200
        )

        a2 = client.post("/v1/chat", json={"msg": "A2 first", "model": "test-model"}, headers=headers_a)
        assert a2.status_code == 200
        a2_id = a2.json()["conversation_id"]

        b1 = client.post("/v1/chat", json={"msg": "B1 first", "model": "test-model"}, headers=headers_b)
        assert b1.status_code == 200
        b1_id = b1.json()["conversation_id"]

        index.add(UUID(a1_id), "user-a", "a1-doc-chunk")
        index.add(UUID(a2_id), "user-a", "a2-doc-chunk")
        index.add(UUID(b1_id), "user-b", "b1-doc-chunk")

        # User B cannot delete User A's conversation -> 404 and data intact.
        wrong_user_del = client.delete(f"/v1/conversations/{a1_id}", headers=headers_b)
        assert wrong_user_del.status_code == 404
        assert wrong_user_del.json() == {"detail": "Conversation not found"}
        assert _count_rows(sqlite_repository, UUID(a1_id)) == 2

        # Regular users cannot delete an unowned legacy conversation -> 404 and row intact.
        legacy_del = client.delete(f"/v1/conversations/{legacy_id}", headers=headers_a)
        assert legacy_del.status_code == 404
        assert legacy_del.json() == {"detail": "Conversation not found"}
        assert _count_rows(sqlite_repository, legacy_id) == 1

        # Owner deletes conversation a1 -> 200 OK with DeletionSummary.
        owner_del = client.delete(f"/v1/conversations/{a1_id}", headers=headers_a)
        assert owner_del.status_code == 200
        assert owner_del.json() == {"deleted_turns": 2, "deleted_index_entries": 1}
        assert _count_rows(sqlite_repository, UUID(a1_id)) == 0

        # Subsequent chat continuation and repeat delete return 404.
        continued = client.post(
            "/v1/chat",
            json={"msg": "After delete", "model": "test-model", "conversation_id": a1_id},
            headers=headers_a,
        )
        assert continued.status_code == 404
        assert client.delete(f"/v1/conversations/{a1_id}", headers=headers_a).status_code == 404

        # Full user deletion removes all remaining User A data while keeping User B and legacy rows intact.
        bulk_del = client.delete("/v1/conversations", headers=headers_a)
        assert bulk_del.status_code == 200
        assert bulk_del.json() == {"deleted_turns": 1, "deleted_index_entries": 1}
        assert _count_rows(sqlite_repository, UUID(a2_id)) == 0
        assert _count_rows(sqlite_repository, UUID(b1_id)) == 1
        assert _count_rows(sqlite_repository, legacy_id) == 1
        assert len(index.entries) == 1
        assert index.entries[0].owner_id == "user-b"

        # Repeating full user deletion when nothing remains is idempotent (200 with zero counts).
        empty_del = client.delete("/v1/conversations", headers=headers_a)
        assert empty_del.status_code == 200
        assert empty_del.json() == {"deleted_turns": 0, "deleted_index_entries": 0}


def test_http_user_initiated_deletion_postgres(
    postgres_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_ai = _StubAIClient()
    monkeypatch.setenv("DATABASE_URL", postgres_url)
    monkeypatch.setenv("AUTH_JWT_SECRET", TEST_JWT_SECRET)
    monkeypatch.delenv("AUTH_JWKS_URL", raising=False)
    monkeypatch.delenv("AUTH_ISSUER", raising=False)
    monkeypatch.delenv("AUTH_AUDIENCE", raising=False)
    monkeypatch.delenv("AUTH_ALGORITHMS", raising=False)
    monkeypatch.setitem(api.dependency_overrides, get_ai_client, lambda: stub_ai)
    get_settings.cache_clear()

    repo = PostgresConversationRepository(postgres_url, history_turn_limit=10)
    headers_a = make_auth_headers("pg-user-a")
    headers_b = make_auth_headers("pg-user-b")

    try:
        with TestClient(api) as client:
            a1 = client.post("/v1/chat", json={"msg": "PG A1", "model": "test-model"}, headers=headers_a)
            assert a1.status_code == 200
            a1_id = a1.json()["conversation_id"]

            a2 = client.post("/v1/chat", json={"msg": "PG A2", "model": "test-model"}, headers=headers_a)
            assert a2.status_code == 200
            a2_id = a2.json()["conversation_id"]

            b1 = client.post("/v1/chat", json={"msg": "PG B1", "model": "test-model"}, headers=headers_b)
            assert b1.status_code == 200
            b1_id = b1.json()["conversation_id"]

            # Cross-user deletion denied with 404.
            assert client.delete(f"/v1/conversations/{a1_id}", headers=headers_b).status_code == 404
            assert _count_rows(repo, UUID(a1_id)) == 1

            # Owner deletes a1.
            del_a1 = client.delete(f"/v1/conversations/{a1_id}", headers=headers_a)
            assert del_a1.status_code == 200
            assert del_a1.json() == {"deleted_turns": 1, "deleted_index_entries": 0}
            assert _count_rows(repo, UUID(a1_id)) == 0

            # Follow-up chat on deleted conversation returns 404.
            assert (
                client.post(
                    "/v1/chat",
                    json={"msg": "After delete", "model": "test-model", "conversation_id": a1_id},
                    headers=headers_a,
                ).status_code
                == 404
            )

            # Full deletion for User A removes a2 while leaving User B untouched.
            del_all = client.delete("/v1/conversations", headers=headers_a)
            assert del_all.status_code == 200
            assert del_all.json() == {"deleted_turns": 1, "deleted_index_entries": 0}
            assert _count_rows(repo, UUID(a2_id)) == 0
            assert _count_rows(repo, UUID(b1_id)) == 1
            assert asyncio.run(repo.get_turns(UUID(b1_id), "pg-user-b")) == [
                ConversationTurn(0, "PG B1", "Reply #3 to: PG B1")
            ]
    finally:
        get_settings.cache_clear()


@pytest.mark.anyio
async def test_get_conversation_repository_applies_retention_days(postgres_url: str) -> None:
    settings = Settings(
        database_url=SecretStr(postgres_url),
        history_turn_limit=5,
        message_retention_days=14,
        _env_file=None,  # type: ignore[call-arg]
    )
    repo = await get_conversation_repository(settings)
    assert isinstance(repo, PostgresConversationRepository)
    assert repo.retention_days == 14
