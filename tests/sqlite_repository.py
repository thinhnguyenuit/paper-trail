import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import UUID

from starlette.concurrency import run_in_threadpool

from paper_trail.conversations.repository import ConversationTurn


class SQLiteConversationRepository:
    def __init__(self, path: Path, history_turn_limit: int) -> None:
        self.path = path
        self.history_turn_limit = history_turn_limit
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("""
                CREATE TABLE conversation_turns (
                    conversation_id TEXT NOT NULL,
                    turn_number INTEGER NOT NULL CHECK (turn_number >= 0),
                    owner_id TEXT NULL CHECK (owner_id IS NULL OR length(trim(owner_id)) > 0),
                    user_message TEXT NOT NULL,
                    assistant_reply TEXT NOT NULL,
                    PRIMARY KEY (conversation_id, turn_number)
                )
            """)
            connection.execute("""
                CREATE INDEX ix_conversation_turns_owner_conversation
                ON conversation_turns (owner_id, conversation_id)
            """)

    async def get_turns(self, conversation_id: UUID, owner_id: str) -> list[ConversationTurn]:
        return await run_in_threadpool(self._get_turns, conversation_id, owner_id)

    def _get_turns(self, conversation_id: UUID, owner_id: str) -> list[ConversationTurn]:
        with closing(sqlite3.connect(self.path)) as connection:
            rows = connection.execute(
                """
                SELECT turn_number, user_message, assistant_reply
                FROM conversation_turns
                WHERE conversation_id = ? AND owner_id = ?
                ORDER BY turn_number DESC
                LIMIT ?
                """,
                (str(conversation_id), owner_id, self.history_turn_limit),
            ).fetchall()
        return [ConversationTurn(*row) for row in reversed(rows)]

    async def append_turn(
        self, conversation_id: UUID, owner_id: str, turn_number: int, message: str, reply: str
    ) -> bool:
        return await run_in_threadpool(self._append_turn, conversation_id, owner_id, turn_number, message, reply)

    def _append_turn(self, conversation_id: UUID, owner_id: str, turn_number: int, message: str, reply: str) -> bool:
        with closing(sqlite3.connect(self.path)) as connection, connection:
            if turn_number == 0:
                cursor = connection.execute(
                    """
                    INSERT INTO conversation_turns (conversation_id, turn_number, owner_id, user_message, assistant_reply)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT (conversation_id, turn_number) DO NOTHING
                    """,
                    (str(conversation_id), turn_number, owner_id, message, reply),
                )
            else:
                cursor = connection.execute(
                    """
                    INSERT INTO conversation_turns (conversation_id, turn_number, owner_id, user_message, assistant_reply)
                    SELECT ?, ?, ?, ?, ?
                    WHERE EXISTS (
                        SELECT 1
                        FROM conversation_turns
                        WHERE conversation_id = ? AND owner_id = ?
                    )
                    ON CONFLICT (conversation_id, turn_number) DO NOTHING
                    """,
                    (str(conversation_id), turn_number, owner_id, message, reply, str(conversation_id), owner_id),
                )
            return cursor.rowcount == 1
