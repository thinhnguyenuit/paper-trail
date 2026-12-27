"""Add conversation retention timestamps and expiration index.

Revision ID: 003
Revises: 002
Create Date: 2026-12-27 00:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import context, op

revision: str = "003"
down_revision: str | Sequence[str] | None = "002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_OWNER_ID_CHECK = "ck_conversation_turns_owner_id_non_blank"
_OWNER_ID_CHECK_SQL = "owner_id IS NULL OR length(trim(owner_id)) > 0"
_OWNER_CONVERSATION_INDEX = "ix_conversation_turns_owner_conversation"
_EXPIRES_AT_INDEX = "ix_conversation_turns_expires_at"


def _sqlite_table_v2() -> sa.Table:
    return sa.Table(
        "conversation_turns",
        sa.MetaData(),
        sa.Column("conversation_id", sa.Uuid(), nullable=False),
        sa.Column("turn_number", sa.BigInteger(), nullable=False),
        sa.Column("user_message", sa.LargeBinary(), nullable=False),
        sa.Column("assistant_reply", sa.LargeBinary(), nullable=False),
        sa.Column("owner_id", sa.Text(), nullable=True),
        sa.CheckConstraint("turn_number >= 0", name="conversation_turns_turn_number_check"),
        sa.CheckConstraint(_OWNER_ID_CHECK_SQL, name=_OWNER_ID_CHECK),
        sa.PrimaryKeyConstraint("conversation_id", "turn_number"),
        sa.Index(_OWNER_CONVERSATION_INDEX, "owner_id", "conversation_id"),
    )


def _sqlite_table_v3() -> sa.Table:
    return sa.Table(
        "conversation_turns",
        sa.MetaData(),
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
        sa.CheckConstraint(_OWNER_ID_CHECK_SQL, name=_OWNER_ID_CHECK),
        sa.PrimaryKeyConstraint("conversation_id", "turn_number"),
        sa.Index(_OWNER_CONVERSATION_INDEX, "owner_id", "conversation_id"),
        sa.Index(_EXPIRES_AT_INDEX, "expires_at"),
    )


def upgrade() -> None:
    if op.get_context().dialect.name == "sqlite":
        copy_from = _sqlite_table_v2() if context.is_offline_mode() else None
        with op.batch_alter_table("conversation_turns", copy_from=copy_from) as batch_op:
            batch_op.add_column(
                sa.Column(
                    "created_at",
                    sa.DateTime(timezone=True),
                    nullable=False,
                    server_default=sa.text("CURRENT_TIMESTAMP"),
                )
            )
            batch_op.add_column(sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True))
            batch_op.create_index(_EXPIRES_AT_INDEX, ["expires_at"])
        return

    op.add_column(
        "conversation_turns",
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("CURRENT_TIMESTAMP"),
        ),
    )
    op.add_column("conversation_turns", sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True))
    op.create_index(_EXPIRES_AT_INDEX, "conversation_turns", ["expires_at"])


def downgrade() -> None:
    if op.get_context().dialect.name == "sqlite":
        copy_from = _sqlite_table_v3() if context.is_offline_mode() else None
        with op.batch_alter_table("conversation_turns", copy_from=copy_from) as batch_op:
            batch_op.drop_index(_EXPIRES_AT_INDEX)
            batch_op.drop_column("expires_at")
            batch_op.drop_column("created_at")
        return

    op.drop_index(_EXPIRES_AT_INDEX, table_name="conversation_turns")
    op.drop_column("conversation_turns", "expires_at")
    op.drop_column("conversation_turns", "created_at")
