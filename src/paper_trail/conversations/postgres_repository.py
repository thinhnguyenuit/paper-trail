from uuid import UUID

from psycopg import AsyncConnection

from paper_trail.conversations.repository import ConversationTurn


class PostgresConversationRepository:
    def __init__(self, database_url: str, history_turn_limit: int) -> None:
        self.database_url = database_url
        self.history_turn_limit = history_turn_limit

    async def get_turns(self, conversation_id: UUID, owner_id: str) -> list[ConversationTurn]:
        async with await AsyncConnection.connect(self.database_url, autocommit=True) as connection:
            cursor = await connection.execute(
                """
                SELECT turn_number, user_message, assistant_reply
                FROM conversation_turns
                WHERE conversation_id = %s AND owner_id = %s
                ORDER BY turn_number DESC
                LIMIT %s
                """,
                (conversation_id, owner_id, self.history_turn_limit),
            )
            rows = await cursor.fetchall()
        return [ConversationTurn(number, message.decode(), reply.decode()) for number, message, reply in reversed(rows)]

    async def append_turn(
        self, conversation_id: UUID, owner_id: str, turn_number: int, message: str, reply: str
    ) -> bool:
        async with await AsyncConnection.connect(self.database_url, autocommit=True) as connection:
            if turn_number == 0:
                cursor = await connection.execute(
                    """
                    INSERT INTO conversation_turns (conversation_id, turn_number, owner_id, user_message, assistant_reply)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (conversation_id, turn_number) DO NOTHING
                    """,
                    (conversation_id, turn_number, owner_id, message.encode(), reply.encode()),
                )
            else:
                cursor = await connection.execute(
                    """
                    INSERT INTO conversation_turns (conversation_id, turn_number, owner_id, user_message, assistant_reply)
                    SELECT %s, %s, %s, %s, %s
                    WHERE EXISTS (
                        SELECT 1
                        FROM conversation_turns
                        WHERE conversation_id = %s AND owner_id = %s
                    )
                    ON CONFLICT (conversation_id, turn_number) DO NOTHING
                    """,
                    (
                        conversation_id,
                        turn_number,
                        owner_id,
                        message.encode(),
                        reply.encode(),
                        conversation_id,
                        owner_id,
                    ),
                )
            return cursor.rowcount == 1
