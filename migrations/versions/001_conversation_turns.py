"""Create conversation_turns table.

Revision ID: 001
Revises:
Create Date: 2026-12-27 00:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "001"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "conversation_turns",
        sa.Column("conversation_id", sa.Uuid(), nullable=False),
        sa.Column("turn_number", sa.BigInteger(), nullable=False),
        sa.Column("user_message", sa.LargeBinary(), nullable=False),
        sa.Column("assistant_reply", sa.LargeBinary(), nullable=False),
        sa.CheckConstraint("turn_number >= 0", name="conversation_turns_turn_number_check"),
        sa.PrimaryKeyConstraint("conversation_id", "turn_number"),
        if_not_exists=True,
    )


def downgrade() -> None:
    op.drop_table("conversation_turns", if_exists=True)
