from datetime import UTC, datetime, timedelta
from uuid import UUID

from psycopg import AsyncConnection

from paper_trail.conversations.repository import ConversationTurn


def _normalize_utc(value: datetime | None) -> datetime:
    current = datetime.now(UTC) if value is None else value
    return current.replace(tzinfo=UTC) if current.tzinfo is None else current.astimezone(UTC)


class PostgresConversationRepository:
    def __init__(self, database_url: str, history_turn_limit: int, retention_days: int = 30) -> None:
        self.database_url = database_url
        self.history_turn_limit = history_turn_limit
        self.retention_days = retention_days

    async def get_turns(self, conversation_id: UUID, owner_id: str) -> list[ConversationTurn]:
        now = datetime.now(UTC)
        async with await AsyncConnection.connect(self.database_url, autocommit=True) as connection:
            cursor = await connection.execute(
                """
                SELECT turn_number, user_message, assistant_reply
                FROM conversation_turns
                WHERE conversation_id = %s
                  AND owner_id = %s
                  AND (expires_at IS NULL OR expires_at > %s)
                ORDER BY turn_number DESC
                LIMIT %s
                """,
                (conversation_id, owner_id, now, self.history_turn_limit),
            )
            rows = await cursor.fetchall()
        return [ConversationTurn(number, message.decode(), reply.decode()) for number, message, reply in reversed(rows)]

    async def append_turn(
        self, conversation_id: UUID, owner_id: str, turn_number: int, message: str, reply: str
    ) -> bool:
        now = datetime.now(UTC)
        expires_at = now + timedelta(days=self.retention_days)
        async with await AsyncConnection.connect(self.database_url, autocommit=True) as connection:
            if turn_number == 0:
                cursor = await connection.execute(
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
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (conversation_id, turn_number) DO NOTHING
                    """,
                    (conversation_id, turn_number, owner_id, message.encode(), reply.encode(), now, expires_at),
                )
            else:
                cursor = await connection.execute(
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
                    SELECT %s, %s, %s, %s, %s, %s, %s
                    WHERE EXISTS (
                        SELECT 1
                        FROM conversation_turns
                        WHERE conversation_id = %s
                          AND owner_id = %s
                          AND (expires_at IS NULL OR expires_at > %s)
                    )
                    ON CONFLICT (conversation_id, turn_number) DO NOTHING
                    """,
                    (
                        conversation_id,
                        turn_number,
                        owner_id,
                        message.encode(),
                        reply.encode(),
                        now,
                        expires_at,
                        conversation_id,
                        owner_id,
                        now,
                    ),
                )
            return cursor.rowcount == 1

    async def delete_conversation(self, conversation_id: UUID, owner_id: str) -> int:
        async with await AsyncConnection.connect(self.database_url, autocommit=True) as connection:
            cursor = await connection.execute(
                """
                DELETE FROM conversation_turns
                WHERE conversation_id = %s AND owner_id = %s
                """,
                (conversation_id, owner_id),
            )
            return cursor.rowcount

    async def delete_owner_conversations(self, owner_id: str) -> int:
        async with await AsyncConnection.connect(self.database_url, autocommit=True) as connection:
            cursor = await connection.execute(
                """
                DELETE FROM conversation_turns
                WHERE owner_id = %s
                """,
                (owner_id,),
            )
            return cursor.rowcount

    async def purge_expired_turns(self, now: datetime | None = None) -> int:
        cutoff = _normalize_utc(now)
        async with await AsyncConnection.connect(self.database_url, autocommit=True) as connection:
            cursor = await connection.execute(
                """
                DELETE FROM conversation_turns
                WHERE expires_at IS NOT NULL AND expires_at <= %s
                """,
                (cutoff,),
            )
            return cursor.rowcount
