from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from psycopg import ProgrammingError
from psycopg.conninfo import conninfo_to_dict
from sqlalchemy import create_engine
from sqlalchemy.engine import URL
from sqlalchemy.pool import NullPool

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ALEMBIC_INI_PATH = PROJECT_ROOT / "alembic.ini"
MIGRATIONS_DIR = PROJECT_ROOT / "migrations"

_POSTGRES_PREFIXES = ("postgres://", "postgresql://")
_PASSTHROUGH_PREFIXES = ("postgresql+psycopg://", "sqlite://")
_CONNINFO_IDENTITY_KEYS = frozenset({"dbname", "host", "user", "service"})

metadata = sa.MetaData()
conversation_turns_table = sa.Table(
    "conversation_turns",
    metadata,
    sa.Column("conversation_id", sa.Uuid(), nullable=False),
    sa.Column("turn_number", sa.BigInteger(), nullable=False),
    sa.Column("user_message", sa.LargeBinary(), nullable=False),
    sa.Column("assistant_reply", sa.LargeBinary(), nullable=False),
    sa.Column("owner_id", sa.Text(), nullable=True),
    sa.Column(
        "created_at",
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.text("CURRENT_TIMESTAMP"),
    ),
    sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
    sa.CheckConstraint("turn_number >= 0", name="conversation_turns_turn_number_check"),
    sa.CheckConstraint(
        "owner_id IS NULL OR length(trim(owner_id)) > 0",
        name="ck_conversation_turns_owner_id_non_blank",
    ),
    sa.PrimaryKeyConstraint("conversation_id", "turn_number"),
    sa.Index("ix_conversation_turns_owner_conversation", "owner_id", "conversation_id"),
    sa.Index("ix_conversation_turns_expires_at", "expires_at"),
)
user_quota_windows_table = sa.Table(
    "user_quota_windows",
    metadata,
    sa.Column("owner_id", sa.Text(), nullable=False),
    sa.Column("window_start", sa.BigInteger(), nullable=False),
    sa.Column("request_count", sa.Integer(), nullable=False),
    sa.CheckConstraint("request_count >= 0", name="ck_user_quota_windows_request_count_non_negative"),
    sa.PrimaryKeyConstraint("owner_id", "window_start"),
)
inference_leases_table = sa.Table(
    "inference_leases",
    metadata,
    sa.Column("lease_id", sa.Uuid(), nullable=False),
    sa.Column("owner_id", sa.Text(), nullable=False),
    sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
    sa.PrimaryKeyConstraint("lease_id"),
    sa.Index("ix_inference_leases_expires_at", "expires_at"),
)


@dataclass(frozen=True, slots=True)
class ConversationTurnRecord:
    """Serialized conversation turn row used to verify migration and restore integrity."""

    conversation_id: UUID
    turn_number: int
    user_message: bytes
    assistant_reply: bytes
    owner_id: str | None = None


def _optional_str(value: object) -> str | None:
    return None if value is None else str(value)


def normalize_alembic_url(url: str) -> str:
    """Normalize a Postgres URL, libpq conninfo string, or SQLite URL for SQLAlchemy/Alembic."""
    stripped = url.strip()
    if not stripped:
        raise ValueError("Database URL must not be blank.")

    for prefix in _POSTGRES_PREFIXES:
        if stripped.startswith(prefix):
            remainder = stripped.removeprefix(prefix)
            if not remainder:
                raise ValueError("Database URL is missing connection target.")
            return f"postgresql+psycopg://{remainder}"

    for prefix in _PASSTHROUGH_PREFIXES:
        if stripped.startswith(prefix):
            remainder = stripped.removeprefix(prefix)
            if not remainder:
                raise ValueError("Database URL is missing connection target.")
            return stripped

    if "://" not in stripped and "=" in stripped:
        try:
            params = conninfo_to_dict(stripped)
        except ProgrammingError as exc:
            raise ValueError("Unsupported or invalid database URL.") from exc
        if _CONNINFO_IDENTITY_KEYS.isdisjoint(params):
            raise ValueError("Unsupported or invalid database URL.")
        port_raw = params.pop("port", None)
        try:
            port = int(str(port_raw)) if port_raw is not None else None
        except ValueError as exc:
            raise ValueError("Database URL contains an invalid port.") from exc
        query = {
            key: str(value)
            for key, value in params.items()
            if key not in {"user", "password", "host", "dbname"} and value is not None
        }
        built = URL.create(
            drivername="postgresql+psycopg",
            username=_optional_str(params.get("user")),
            password=_optional_str(params.get("password")),
            host=_optional_str(params.get("host")),
            port=port,
            database=_optional_str(params.get("dbname")),
            query=query,
        )
        return built.render_as_string(hide_password=False)

    raise ValueError("Unsupported or invalid database URL.")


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
