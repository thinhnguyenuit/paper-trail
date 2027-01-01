"""Add per-user quota windows and inference lease tables.

Revision ID: 004
Revises: 003
Create Date: 2026-12-27 00:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "004"
down_revision: str | Sequence[str] | None = "003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_INFERENCE_LEASES_EXPIRES_AT_INDEX = "ix_inference_leases_expires_at"


def upgrade() -> None:
    op.create_table(
        "user_quota_windows",
        sa.Column("owner_id", sa.Text(), nullable=False),
        sa.Column("window_start", sa.BigInteger(), nullable=False),
        sa.Column("request_count", sa.Integer(), nullable=False),
        sa.CheckConstraint("request_count >= 0", name="ck_user_quota_windows_request_count_non_negative"),
        sa.PrimaryKeyConstraint("owner_id", "window_start"),
        if_not_exists=True,
    )
    op.create_table(
        "inference_leases",
        sa.Column("lease_id", sa.Uuid(), nullable=False),
        sa.Column("owner_id", sa.Text(), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("lease_id"),
        if_not_exists=True,
    )
    op.create_index(
        _INFERENCE_LEASES_EXPIRES_AT_INDEX,
        "inference_leases",
        ["expires_at"],
        if_not_exists=True,
    )


def downgrade() -> None:
    op.drop_index(_INFERENCE_LEASES_EXPIRES_AT_INDEX, table_name="inference_leases", if_exists=True)
    op.drop_table("inference_leases", if_exists=True)
    op.drop_table("user_quota_windows", if_exists=True)
