from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from sqlalchemy import create_engine
from sqlalchemy.pool import NullPool

from paper_trail.db.engine import normalize_database_url as normalize_alembic_url
from paper_trail.db.schema import conversation_turns_table

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ALEMBIC_INI_PATH = PROJECT_ROOT / "alembic.ini"
MIGRATIONS_DIR = PROJECT_ROOT / "migrations"


@dataclass(frozen=True, slots=True)
class ConversationTurnRecord:
    """Serialized conversation turn row used to verify migration and restore integrity."""

    conversation_id: UUID
    turn_number: int
    user_message: bytes
    assistant_reply: bytes
    owner_id: str | None = None


def build_alembic_config(database_url: str) -> Config:
    """Build a programmatic Alembic Config bound to the normalized database URL."""
    normalized_url = normalize_alembic_url(database_url)
    config = Config(str(ALEMBIC_INI_PATH))
    config.set_main_option("script_location", str(MIGRATIONS_DIR))
    # Escape '%' for configparser interpolation while also providing the exact URL via attributes.
    config.set_main_option("sqlalchemy.url", normalized_url.replace("%", "%%"))
    config.attributes["database_url"] = normalized_url
    config.attributes["configure_logger"] = False
    return config


def upgrade_database(database_url: str, revision: str = "head") -> None:
    """Apply Alembic migrations up to the target revision."""
    command.upgrade(build_alembic_config(database_url), revision)


def downgrade_database(database_url: str, revision: str = "base") -> None:
    """Revert Alembic migrations down to the target revision."""
    command.downgrade(build_alembic_config(database_url), revision)


def stamp_database(database_url: str, revision: str = "head") -> None:
    """Record the target revision in alembic_version without running migration DDL."""
    command.stamp(build_alembic_config(database_url), revision)


def get_current_revision(database_url: str) -> str | None:
    """Return the active Alembic revision for the database, or None if unversioned."""
    engine = create_engine(normalize_alembic_url(database_url), poolclass=NullPool)
    try:
        with engine.connect() as connection:
            context = MigrationContext.configure(connection)
            return context.get_current_revision()
    finally:
        engine.dispose()


def _has_owner_id_column(connection: sa.Connection) -> bool:
    columns = {column["name"] for column in sa.inspect(connection).get_columns("conversation_turns")}
    return "owner_id" in columns


def snapshot_conversation_turns(database_url: str) -> list[ConversationTurnRecord]:
    """Capture all conversation_turns rows ordered by (conversation_id, turn_number)."""
    engine = create_engine(normalize_alembic_url(database_url), poolclass=NullPool)
    try:
        with engine.connect() as connection:
            if _has_owner_id_column(connection):
                rows_with_owner = connection.execute(
                    sa.select(
                        conversation_turns_table.c.conversation_id,
                        conversation_turns_table.c.turn_number,
                        conversation_turns_table.c.user_message,
                        conversation_turns_table.c.assistant_reply,
                        conversation_turns_table.c.owner_id,
                    ).order_by(
                        conversation_turns_table.c.conversation_id,
                        conversation_turns_table.c.turn_number,
                    )
                ).all()
                return [
                    ConversationTurnRecord(
                        conversation_id=conversation_id,
                        turn_number=turn_number,
                        user_message=bytes(user_message),
                        assistant_reply=bytes(assistant_reply),
                        owner_id=owner_id,
                    )
                    for conversation_id, turn_number, user_message, assistant_reply, owner_id in rows_with_owner
                ]

            rows_legacy = connection.execute(
                sa.select(
                    conversation_turns_table.c.conversation_id,
                    conversation_turns_table.c.turn_number,
                    conversation_turns_table.c.user_message,
                    conversation_turns_table.c.assistant_reply,
                ).order_by(
                    conversation_turns_table.c.conversation_id,
                    conversation_turns_table.c.turn_number,
                )
            ).all()
            return [
                ConversationTurnRecord(
                    conversation_id=conversation_id,
                    turn_number=turn_number,
                    user_message=bytes(user_message),
                    assistant_reply=bytes(assistant_reply),
                )
                for conversation_id, turn_number, user_message, assistant_reply in rows_legacy
            ]
    finally:
        engine.dispose()


def restore_conversation_turns(database_url: str, records: Sequence[ConversationTurnRecord]) -> int:
    """Restore conversation_turns records inside a single transaction, returning row count."""
    if not records:
        return 0

    engine = create_engine(normalize_alembic_url(database_url), poolclass=NullPool)
    try:
        with engine.begin() as connection:
            has_owner_id = _has_owner_id_column(connection)
            payload = [
                {
                    "conversation_id": record.conversation_id,
                    "turn_number": record.turn_number,
                    "user_message": record.user_message,
                    "assistant_reply": record.assistant_reply,
                    **({"owner_id": record.owner_id} if has_owner_id else {}),
                }
                for record in records
            ]
            connection.execute(conversation_turns_table.insert(), payload)
    finally:
        engine.dispose()
    return len(records)


def verify_conversation_turns_snapshot(database_url: str, expected: Sequence[ConversationTurnRecord]) -> None:
    """Verify persisted conversation turns exactly match an expected snapshot."""
    expected_sorted = sorted(expected, key=lambda record: (record.conversation_id, record.turn_number))
    actual = snapshot_conversation_turns(database_url)
    if actual != expected_sorted:
        raise ValueError(
            f"Conversation turn snapshot mismatch: expected {len(expected_sorted)} turn(s), found {len(actual)}."
        )
