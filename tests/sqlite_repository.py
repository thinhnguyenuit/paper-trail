import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

from starlette.concurrency import run_in_threadpool

from paper_trail.conversations.repository import ConversationTurn


def _format_utc(value: datetime | None = None) -> str:
    current = datetime.now(UTC) if value is None else value
    normalized = current.replace(tzinfo=UTC) if current.tzinfo is None else current.astimezone(UTC)
    return normalized.isoformat(timespec="microseconds")


class SQLiteConversationRepository:
    def __init__(self, path: Path, history_turn_limit: int, retention_days: int = 30) -> None:
        self.path = path
        self.history_turn_limit = history_turn_limit
        self.retention_days = retention_days
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("""
                CREATE TABLE conversation_turns (
                    conversation_id TEXT NOT NULL,
                    turn_number INTEGER NOT NULL CHECK (turn_number >= 0),
                    owner_id TEXT NULL CHECK (owner_id IS NULL OR length(trim(owner_id)) > 0),
                    user_message TEXT NOT NULL,
                    assistant_reply TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    expires_at TEXT NULL,
                    PRIMARY KEY (conversation_id, turn_number)
                )
            """)
            connection.execute("""
                CREATE INDEX ix_conversation_turns_owner_conversation
                ON conversation_turns (owner_id, conversation_id)
            """)
            connection.execute("""
                CREATE INDEX ix_conversation_turns_expires_at
                ON conversation_turns (expires_at)
            """)

    async def get_turns(self, conversation_id: UUID, owner_id: str) -> list[ConversationTurn]:
        return await run_in_threadpool(self._get_turns, conversation_id, owner_id)

    def _get_turns(self, conversation_id: UUID, owner_id: str) -> list[ConversationTurn]:
        now_iso = _format_utc()
        with closing(sqlite3.connect(self.path)) as connection:
            rows = connection.execute(
                """
                SELECT turn_number, user_message, assistant_reply
                FROM conversation_turns
                WHERE conversation_id = ?
                  AND owner_id = ?
                  AND (expires_at IS NULL OR expires_at > ?)
                ORDER BY turn_number DESC
                LIMIT ?
                """,
                (str(conversation_id), owner_id, now_iso, self.history_turn_limit),
            ).fetchall()
        return [ConversationTurn(*row) for row in reversed(rows)]

    async def append_turn(
        self, conversation_id: UUID, owner_id: str, turn_number: int, message: str, reply: str
    ) -> bool:
        return await run_in_threadpool(self._append_turn, conversation_id, owner_id, turn_number, message, reply)

    def _append_turn(self, conversation_id: UUID, owner_id: str, turn_number: int, message: str, reply: str) -> bool:
        now = datetime.now(UTC)
        now_iso = _format_utc(now)
        expires_iso = _format_utc(now + timedelta(days=self.retention_days))
        with closing(sqlite3.connect(self.path)) as connection, connection:
            if turn_number == 0:
                cursor = connection.execute(
                    """
                    INSERT INTO conversation_turns (
                        conversation_id,
                        turn_number,
                        owner_id,
                        user_message,
                        assistant_reply,
                        created_at,
                        expires_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT (conversation_id, turn_number) DO NOTHING
                    """,
                    (str(conversation_id), turn_number, owner_id, message, reply, now_iso, expires_iso),
                )
            else:
                cursor = connection.execute(
                    """
                    INSERT INTO conversation_turns (
                        conversation_id,
                        turn_number,
                        owner_id,
                        user_message,
                        assistant_reply,
                        created_at,
                        expires_at
                    )
                    SELECT ?, ?, ?, ?, ?, ?, ?
                    WHERE EXISTS (
                        SELECT 1
                        FROM conversation_turns
                        WHERE conversation_id = ?
                          AND owner_id = ?
                          AND (expires_at IS NULL OR expires_at > ?)
                    )
                    ON CONFLICT (conversation_id, turn_number) DO NOTHING
                    """,
                    (
                        str(conversation_id),
                        turn_number,
                        owner_id,
                        message,
                        reply,
                        now_iso,
                        expires_iso,
                        str(conversation_id),
                        owner_id,
                        now_iso,
                    ),
                )
            return cursor.rowcount == 1

    async def delete_conversation(self, conversation_id: UUID, owner_id: str) -> int:
        return await run_in_threadpool(self._delete_conversation, conversation_id, owner_id)

    def _delete_conversation(self, conversation_id: UUID, owner_id: str) -> int:
        with closing(sqlite3.connect(self.path)) as connection, connection:
            cursor = connection.execute(
                """
                DELETE FROM conversation_turns
                WHERE conversation_id = ? AND owner_id = ?
                """,
                (str(conversation_id), owner_id),
            )
            return cursor.rowcount

    async def delete_owner_conversations(self, owner_id: str) -> int:
        return await run_in_threadpool(self._delete_owner_conversations, owner_id)

    def _delete_owner_conversations(self, owner_id: str) -> int:
        with closing(sqlite3.connect(self.path)) as connection, connection:
            cursor = connection.execute(
                """
                DELETE FROM conversation_turns
                WHERE owner_id = ?
                """,
                (owner_id,),
            )
            return cursor.rowcount

    async def purge_expired_turns(self, now: datetime | None = None) -> int:
        return await run_in_threadpool(self._purge_expired_turns, now)

    def _purge_expired_turns(self, now: datetime | None = None) -> int:
        cutoff_iso = _format_utc(now)
        with closing(sqlite3.connect(self.path)) as connection, connection:
            cursor = connection.execute(
                """
                DELETE FROM conversation_turns
                WHERE expires_at IS NOT NULL AND expires_at <= ?
                """,
                (cutoff_iso,),
            )
            return cursor.rowcount
