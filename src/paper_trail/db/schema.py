import sqlalchemy as sa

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
