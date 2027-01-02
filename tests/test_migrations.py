import asyncio
from collections.abc import Iterator
from os import getenv
from pathlib import Path
from uuid import uuid4

import pytest
import sqlalchemy as sa
from alembic import command
from psycopg import connect, sql
from psycopg.conninfo import make_conninfo

from paper_trail.conversations.postgres_repository import PostgresConversationRepository
from paper_trail.conversations.repository import ConversationTurn
from paper_trail.db import (
    ConversationTurnRecord,
    build_alembic_config,
    downgrade_database,
    get_current_revision,
    normalize_alembic_url,
    restore_conversation_turns,
    snapshot_conversation_turns,
    stamp_database,
    upgrade_database,
    verify_conversation_turns_snapshot,
)
from paper_trail.db.engine import Database

SQL_INITIAL_MIGRATION = Path(__file__).resolve().parents[1] / "migrations" / "001_conversation_turns.sql"


def _sqlite_url(path: Path) -> str:
    return f"sqlite:///{path}"


def _table_exists(database_url: str, table_name: str, *, schema: str | None = None) -> bool:
    engine = sa.create_engine(normalize_alembic_url(database_url), poolclass=sa.pool.NullPool)
    try:
        with engine.connect() as connection:
            return sa.inspect(connection).has_table(table_name, schema=schema)
    finally:
        engine.dispose()


@pytest.fixture
def isolated_postgres_schema() -> Iterator[tuple[str, str]]:
    database_url = getenv("TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("Set TEST_DATABASE_URL to a direct Postgres URL for migration tests")

    schema = f"paper_trail_mig_{uuid4().hex}"
    with connect(database_url, autocommit=True) as connection:
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            schema_url = make_conninfo(database_url, options=f"-c search_path={schema}")
            yield schema, schema_url
        finally:
            connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


@pytest.mark.parametrize(
    ("raw_url", "expected"),
    [
        (
            "postgres://user:pass@ep-example.region.aws.neon.tech/neondb?sslmode=require",
            "postgresql+psycopg://user:pass@ep-example.region.aws.neon.tech/neondb?sslmode=require",
        ),
        (
            "postgresql://user:pass@localhost:5432/postgres",
            "postgresql+psycopg://user:pass@localhost:5432/postgres",
        ),
        (
            "postgresql+psycopg://user:pass@localhost:5432/postgres",
            "postgresql+psycopg://user:pass@localhost:5432/postgres",
        ),
        (
            "sqlite:///tmp/paper_trail.sqlite3",
            "sqlite:///tmp/paper_trail.sqlite3",
        ),
        (
            "sqlite:///:memory:",
            "sqlite:///:memory:",
        ),
        (
            "  postgresql://user:pass@localhost/neondb  ",
            "postgresql+psycopg://user:pass@localhost/neondb",
        ),
        (
            "postgres://localhost/db?options=https://example.com",
            "postgresql+psycopg://localhost/db?options=https://example.com",
        ),
        (
            "host=/tmp dbname=paper",
            "postgresql+psycopg:///paper?host=%2Ftmp",
        ),
        (
            "host=/tmp port=5432 dbname=paper",
            "postgresql+psycopg:///paper?host=%2Ftmp&port=5432",
        ),
    ],
)
def test_normalize_alembic_url_valid(raw_url: str, expected: str) -> None:
    assert normalize_alembic_url(raw_url) == expected


def test_normalize_alembic_url_conninfo() -> None:
    conninfo = make_conninfo(
        "postgresql://postgres:secret@localhost:5432/postgres",
        options="-c search_path=isolated_schema",
    )
    normalized = normalize_alembic_url(conninfo)
    assert normalized.startswith("postgresql+psycopg://postgres:secret@localhost:5432/postgres?")
    assert "options=-c+search_path%3Disolated_schema" in normalized

    minimal_conninfo = "host=localhost dbname=neondb"
    assert normalize_alembic_url(minimal_conninfo) == "postgresql+psycopg://localhost/neondb"


@pytest.mark.parametrize(
    "invalid_url",
    [
        "",
        "   ",
        "postgres://",
        "postgresql://",
        "postgresql+psycopg://",
        "sqlite://",
        "http://example.com",
        "mysql://user:super-secret@localhost/db",
        "not-a-database-url",
        "user=postgres 'unterminated",
        "sslmode=require",
        "host=localhost port=not-a-port",
    ],
)
def test_normalize_alembic_url_invalid_never_leaks_input(invalid_url: str) -> None:
    with pytest.raises(ValueError) as exc_info:
        normalize_alembic_url(invalid_url)
    assert "super-secret" not in str(exc_info.value)


def test_build_alembic_config_handles_percent_encoded_url() -> None:
    conninfo = make_conninfo(
        "postgresql://postgres:p%40ss@localhost:5432/postgres",
        options="-c search_path=test_schema",
    )
    config = build_alembic_config(conninfo)
    expected = normalize_alembic_url(conninfo)
    assert config.attributes["database_url"] == expected
    assert config.get_main_option("sqlalchemy.url") == expected
    assert config.attributes["configure_logger"] is False


def test_sqlite_upgrade_downgrade_reupgrade_and_stamp(tmp_path: Path) -> None:
    db_url = _sqlite_url(tmp_path / "migrations.sqlite3")

    assert get_current_revision(db_url) is None
    assert not _table_exists(db_url, "conversation_turns")
    assert not _table_exists(db_url, "user_quota_windows")
    assert not _table_exists(db_url, "inference_leases")

    upgrade_database(db_url)
    assert get_current_revision(db_url) == "004"
    assert _table_exists(db_url, "conversation_turns")
    assert _table_exists(db_url, "user_quota_windows")
    assert _table_exists(db_url, "inference_leases")

    # Running upgrade again on an already-upgraded database is a safe no-op.
    upgrade_database(db_url)
    assert get_current_revision(db_url) == "004"

    downgrade_database(db_url)
    assert get_current_revision(db_url) is None
    assert not _table_exists(db_url, "conversation_turns")
    assert not _table_exists(db_url, "user_quota_windows")
    assert not _table_exists(db_url, "inference_leases")

    upgrade_database(db_url)
    assert get_current_revision(db_url) == "004"
    assert _table_exists(db_url, "conversation_turns")
    assert _table_exists(db_url, "user_quota_windows")
    assert _table_exists(db_url, "inference_leases")

    stamp_database(db_url, "base")
    assert get_current_revision(db_url) is None
    assert _table_exists(db_url, "conversation_turns")

    stamp_database(db_url, "004")
    assert get_current_revision(db_url) == "004"


def test_sqlite_migration_001_002_roundtrip_preserves_turns(tmp_path: Path) -> None:
    db_url = _sqlite_url(tmp_path / "migration_002_roundtrip.sqlite3")
    upgrade_database(db_url, "001")
    assert get_current_revision(db_url) == "001"

    first_id = uuid4()
    second_id = uuid4()
    legacy_records = [
        ConversationTurnRecord(first_id, 0, b"Legacy Q1", b"Legacy A1"),
        ConversationTurnRecord(first_id, 1, b"Legacy Q2", b"Legacy A2"),
        ConversationTurnRecord(second_id, 0, b"Other Q1", b"Other A1"),
    ]
    assert restore_conversation_turns(db_url, legacy_records) == 3

    upgrade_database(db_url, "002")
    assert get_current_revision(db_url) == "002"
    verify_conversation_turns_snapshot(db_url, legacy_records)

    downgrade_database(db_url, "001")
    assert get_current_revision(db_url) == "001"
    verify_conversation_turns_snapshot(db_url, legacy_records)

    upgrade_database(db_url, "002")
    assert get_current_revision(db_url) == "002"
    verify_conversation_turns_snapshot(db_url, legacy_records)


def test_sqlite_migration_002_003_roundtrip_preserves_turns(tmp_path: Path) -> None:
    db_url = _sqlite_url(tmp_path / "migration_003_roundtrip.sqlite3")
    upgrade_database(db_url, "002")
    assert get_current_revision(db_url) == "002"

    first_id = uuid4()
    second_id = uuid4()
    records = [
        ConversationTurnRecord(first_id, 0, b"Owned Q1", b"Owned A1", owner_id="user-a"),
        ConversationTurnRecord(first_id, 1, b"Owned Q2", b"Owned A2", owner_id="user-a"),
        ConversationTurnRecord(second_id, 0, b"Legacy Q1", b"Legacy A1", owner_id=None),
    ]
    assert restore_conversation_turns(db_url, records) == 3

    upgrade_database(db_url, "003")
    assert get_current_revision(db_url) == "003"
    verify_conversation_turns_snapshot(db_url, records)

    downgrade_database(db_url, "002")
    assert get_current_revision(db_url) == "002"
    verify_conversation_turns_snapshot(db_url, records)

    upgrade_database(db_url, "003")
    assert get_current_revision(db_url) == "003"
    verify_conversation_turns_snapshot(db_url, records)


def test_sqlite_migration_003_004_roundtrip_preserves_turns(tmp_path: Path) -> None:
    db_url = _sqlite_url(tmp_path / "migration_004_roundtrip.sqlite3")
    upgrade_database(db_url, "003")
    assert get_current_revision(db_url) == "003"
    assert not _table_exists(db_url, "user_quota_windows")
    assert not _table_exists(db_url, "inference_leases")

    first_id = uuid4()
    second_id = uuid4()
    records = [
        ConversationTurnRecord(first_id, 0, b"Owned Q1", b"Owned A1", owner_id="user-a"),
        ConversationTurnRecord(first_id, 1, b"Owned Q2", b"Owned A2", owner_id="user-a"),
        ConversationTurnRecord(second_id, 0, b"Legacy Q1", b"Legacy A1", owner_id=None),
    ]
    assert restore_conversation_turns(db_url, records) == 3

    upgrade_database(db_url, "004")
    assert get_current_revision(db_url) == "004"
    assert _table_exists(db_url, "user_quota_windows")
    assert _table_exists(db_url, "inference_leases")
    verify_conversation_turns_snapshot(db_url, records)

    downgrade_database(db_url, "003")
    assert get_current_revision(db_url) == "003"
    assert not _table_exists(db_url, "user_quota_windows")
    assert not _table_exists(db_url, "inference_leases")
    verify_conversation_turns_snapshot(db_url, records)

    upgrade_database(db_url, "004")
    assert get_current_revision(db_url) == "004"
    assert _table_exists(db_url, "user_quota_windows")
    assert _table_exists(db_url, "inference_leases")
    verify_conversation_turns_snapshot(db_url, records)


def test_sqlite_backup_and_restore_preserves_turns_and_bytes(tmp_path: Path) -> None:
    db_url = _sqlite_url(tmp_path / "backup_restore.sqlite3")
    upgrade_database(db_url)

    assert restore_conversation_turns(db_url, []) == 0

    first_id = uuid4()
    second_id = uuid4()
    records = [
        ConversationTurnRecord(
            conversation_id=first_id,
            turn_number=0,
            user_message="Revenue in Q4 📊\x00".encode(),
            assistant_reply=b"Q4 revenue was $4.2M.\x00",
            owner_id="user-a",
        ),
        ConversationTurnRecord(
            conversation_id=first_id,
            turn_number=1,
            user_message=b"Compare with Q3",
            assistant_reply=b"Up 12% QoQ.",
            owner_id="user-a",
        ),
        ConversationTurnRecord(
            conversation_id=second_id,
            turn_number=0,
            user_message="Unicode check: café 日本語".encode(),
            assistant_reply="Confirmed: café 日本語".encode(),
            owner_id=None,
        ),
    ]

    assert restore_conversation_turns(db_url, records) == 3
    snapshot = snapshot_conversation_turns(db_url)
    verify_conversation_turns_snapshot(db_url, records)

    # Simulate destructive schema rebuild: downgrade -> upgrade -> restore.
    downgrade_database(db_url)
    assert not _table_exists(db_url, "conversation_turns")

    upgrade_database(db_url)
    assert snapshot_conversation_turns(db_url) == []

    assert restore_conversation_turns(db_url, snapshot) == 3
    verify_conversation_turns_snapshot(db_url, records)

    # Mismatch detection raises ValueError without leaking raw payloads.
    tampered = [*records[:-1], ConversationTurnRecord(second_id, 0, b"tampered", b"reply")]
    with pytest.raises(ValueError, match="snapshot mismatch") as exc_info:
        verify_conversation_turns_snapshot(db_url, tampered)
    assert "Revenue in Q4" not in str(exc_info.value)


def test_offline_sql_generation(tmp_path: Path) -> None:
    db_url = _sqlite_url(tmp_path / "offline.sqlite3")
    config = build_alembic_config(db_url)
    command.upgrade(config, "head", sql=True)
    command.downgrade(config, "004:003", sql=True)
    command.downgrade(config, "003:002", sql=True)
    command.downgrade(config, "002:001", sql=True)


def test_postgres_upgrade_downgrade_and_reupgrade(isolated_postgres_schema: tuple[str, str]) -> None:
    schema, schema_url = isolated_postgres_schema

    assert get_current_revision(schema_url) is None
    assert not _table_exists(schema_url, "conversation_turns", schema=schema)
    assert not _table_exists(schema_url, "user_quota_windows", schema=schema)
    assert not _table_exists(schema_url, "inference_leases", schema=schema)
    assert not _table_exists(schema_url, "alembic_version", schema=schema)

    upgrade_database(schema_url)
    assert get_current_revision(schema_url) == "004"
    assert _table_exists(schema_url, "conversation_turns", schema=schema)
    assert _table_exists(schema_url, "user_quota_windows", schema=schema)
    assert _table_exists(schema_url, "inference_leases", schema=schema)
    assert _table_exists(schema_url, "alembic_version", schema=schema)

    downgrade_database(schema_url, "003")
    assert get_current_revision(schema_url) == "003"
    assert _table_exists(schema_url, "conversation_turns", schema=schema)
    assert not _table_exists(schema_url, "user_quota_windows", schema=schema)
    assert not _table_exists(schema_url, "inference_leases", schema=schema)

    downgrade_database(schema_url, "002")
    assert get_current_revision(schema_url) == "002"
    assert _table_exists(schema_url, "conversation_turns", schema=schema)

    upgrade_database(schema_url, "003")
    assert get_current_revision(schema_url) == "003"

    downgrade_database(schema_url, "001")
    assert get_current_revision(schema_url) == "001"
    assert _table_exists(schema_url, "conversation_turns", schema=schema)

    upgrade_database(schema_url, "004")
    assert get_current_revision(schema_url) == "004"
    assert _table_exists(schema_url, "user_quota_windows", schema=schema)
    assert _table_exists(schema_url, "inference_leases", schema=schema)

    downgrade_database(schema_url)
    assert get_current_revision(schema_url) is None
    assert not _table_exists(schema_url, "conversation_turns", schema=schema)
    assert not _table_exists(schema_url, "user_quota_windows", schema=schema)
    assert not _table_exists(schema_url, "inference_leases", schema=schema)

    upgrade_database(schema_url)
    assert get_current_revision(schema_url) == "004"
    assert _table_exists(schema_url, "conversation_turns", schema=schema)
    assert _table_exists(schema_url, "user_quota_windows", schema=schema)
    assert _table_exists(schema_url, "inference_leases", schema=schema)


def test_postgres_upgrade_preexisting_sql_database_preserves_turns(
    isolated_postgres_schema: tuple[str, str],
) -> None:
    schema, schema_url = isolated_postgres_schema

    # Initialize the schema with the legacy raw SQL script before Alembic tracks it.
    with connect(schema_url) as connection:
        connection.execute(SQL_INITIAL_MIGRATION.read_bytes())

    first_id = uuid4()
    second_id = uuid4()
    legacy_records = [
        ConversationTurnRecord(first_id, 0, "Hi 👋\x00".encode(), b"Hello!\x00"),
        ConversationTurnRecord(first_id, 1, b"Follow-up", b"Second reply"),
        ConversationTurnRecord(second_id, 0, b"10-K filing", b"Summary ready"),
    ]
    assert restore_conversation_turns(schema_url, legacy_records) == 3

    before_snapshot = snapshot_conversation_turns(schema_url)
    assert get_current_revision(schema_url) is None

    # Upgrading an already-initialized database succeeds idempotently and preserves all data with NULL owner_id.
    upgrade_database(schema_url)
    assert get_current_revision(schema_url) == "004"
    assert _table_exists(schema_url, "alembic_version", schema=schema)
    verify_conversation_turns_snapshot(schema_url, before_snapshot)

    # Pre-existing unowned rows are isolated from authenticated users.
    repository = PostgresConversationRepository(Database(schema_url), history_turn_limit=10)
    assert asyncio.run(repository.get_turns(first_id, "user-a")) == []
    assert asyncio.run(repository.get_turns(second_id, "user-a")) == []
    assert not asyncio.run(repository.append_turn(first_id, "user-a", 2, "Attempted hijack", "Denied"))

    # Downgrading back through 003, 002, and 001 and re-upgrading to 004 preserves conversation_id and turn_number.
    downgrade_database(schema_url, "003")
    assert get_current_revision(schema_url) == "003"
    verify_conversation_turns_snapshot(schema_url, before_snapshot)

    downgrade_database(schema_url, "002")
    assert get_current_revision(schema_url) == "002"
    verify_conversation_turns_snapshot(schema_url, before_snapshot)

    downgrade_database(schema_url, "001")
    assert get_current_revision(schema_url) == "001"
    verify_conversation_turns_snapshot(schema_url, before_snapshot)

    upgrade_database(schema_url, "004")
    assert get_current_revision(schema_url) == "004"
    verify_conversation_turns_snapshot(schema_url, before_snapshot)


def test_postgres_migration_002_003_roundtrip_preserves_owned_turns(
    isolated_postgres_schema: tuple[str, str],
) -> None:
    _schema, schema_url = isolated_postgres_schema
    upgrade_database(schema_url, "002")
    assert get_current_revision(schema_url) == "002"

    first_id = uuid4()
    second_id = uuid4()
    records = [
        ConversationTurnRecord(first_id, 0, b"Owned Q1", b"Owned A1", owner_id="user-a"),
        ConversationTurnRecord(first_id, 1, b"Owned Q2", b"Owned A2", owner_id="user-a"),
        ConversationTurnRecord(second_id, 0, b"Unowned Q1", b"Unowned A1", owner_id=None),
    ]
    assert restore_conversation_turns(schema_url, records) == 3

    upgrade_database(schema_url, "003")
    assert get_current_revision(schema_url) == "003"
    verify_conversation_turns_snapshot(schema_url, records)

    downgrade_database(schema_url, "002")
    assert get_current_revision(schema_url) == "002"
    verify_conversation_turns_snapshot(schema_url, records)

    upgrade_database(schema_url, "003")
    assert get_current_revision(schema_url) == "003"
    verify_conversation_turns_snapshot(schema_url, records)


def test_postgres_migration_003_004_roundtrip_preserves_turns(
    isolated_postgres_schema: tuple[str, str],
) -> None:
    schema, schema_url = isolated_postgres_schema
    upgrade_database(schema_url, "003")
    assert get_current_revision(schema_url) == "003"
    assert not _table_exists(schema_url, "user_quota_windows", schema=schema)
    assert not _table_exists(schema_url, "inference_leases", schema=schema)

    first_id = uuid4()
    second_id = uuid4()
    records = [
        ConversationTurnRecord(first_id, 0, b"Owned Q1", b"Owned A1", owner_id="user-a"),
        ConversationTurnRecord(first_id, 1, b"Owned Q2", b"Owned A2", owner_id="user-a"),
        ConversationTurnRecord(second_id, 0, b"Unowned Q1", b"Unowned A1", owner_id=None),
    ]
    assert restore_conversation_turns(schema_url, records) == 3

    upgrade_database(schema_url, "004")
    assert get_current_revision(schema_url) == "004"
    assert _table_exists(schema_url, "user_quota_windows", schema=schema)
    assert _table_exists(schema_url, "inference_leases", schema=schema)
    verify_conversation_turns_snapshot(schema_url, records)

    downgrade_database(schema_url, "003")
    assert get_current_revision(schema_url) == "003"
    assert not _table_exists(schema_url, "user_quota_windows", schema=schema)
    assert not _table_exists(schema_url, "inference_leases", schema=schema)
    verify_conversation_turns_snapshot(schema_url, records)

    upgrade_database(schema_url, "004")
    assert get_current_revision(schema_url) == "004"
    assert _table_exists(schema_url, "user_quota_windows", schema=schema)
    assert _table_exists(schema_url, "inference_leases", schema=schema)
    verify_conversation_turns_snapshot(schema_url, records)


def test_postgres_stamp_existing_sql_database(isolated_postgres_schema: tuple[str, str]) -> None:
    schema, schema_url = isolated_postgres_schema

    with connect(schema_url) as connection:
        connection.execute(SQL_INITIAL_MIGRATION.read_bytes())

    conversation_id = uuid4()
    legacy = [ConversationTurnRecord(conversation_id, 0, b"Existing turn", b"Existing reply")]
    assert restore_conversation_turns(schema_url, legacy) == 1

    stamp_database(schema_url, "001")
    assert get_current_revision(schema_url) == "001"
    assert _table_exists(schema_url, "alembic_version", schema=schema)
    verify_conversation_turns_snapshot(schema_url, legacy)

    upgrade_database(schema_url, "head")
    assert get_current_revision(schema_url) == "004"
    verify_conversation_turns_snapshot(schema_url, legacy)


def test_postgres_backup_and_restore_simulation(isolated_postgres_schema: tuple[str, str]) -> None:
    schema, schema_url = isolated_postgres_schema
    upgrade_database(schema_url)

    repository = PostgresConversationRepository(Database(schema_url), history_turn_limit=10)
    first_id = uuid4()
    second_id = uuid4()
    assert asyncio.run(repository.append_turn(first_id, "user-a", 0, "Q1 revenue\x00💰", "Revenue: $1.2B\x00"))
    assert asyncio.run(repository.append_turn(first_id, "user-a", 1, "Operating margin?", "24.5%"))
    assert asyncio.run(repository.append_turn(second_id, "user-b", 0, "Debt maturity", "2029 senior notes"))

    backup = snapshot_conversation_turns(schema_url)
    assert len(backup) == 3

    downgrade_database(schema_url)
    assert not _table_exists(schema_url, "conversation_turns", schema=schema)

    upgrade_database(schema_url)
    assert _table_exists(schema_url, "conversation_turns", schema=schema)
    assert snapshot_conversation_turns(schema_url) == []

    assert restore_conversation_turns(schema_url, backup) == 3
    verify_conversation_turns_snapshot(schema_url, backup)

    assert asyncio.run(repository.get_turns(first_id, "user-a")) == [
        ConversationTurn(0, "Q1 revenue\x00💰", "Revenue: $1.2B\x00"),
        ConversationTurn(1, "Operating margin?", "24.5%"),
    ]
    assert asyncio.run(repository.get_turns(second_id, "user-b")) == [
        ConversationTurn(0, "Debt maturity", "2029 senior notes"),
    ]
