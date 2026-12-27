from uuid import UUID

from psycopg import AsyncConnection

from paper_trail.conversations.repository import ConversationTurn


class PostgresConversationRepository:
    def __init__(self, database_url: str, history_turn_limit: int) -> None:
        self.database_url = database_url
        self.history_turn_limit = history_turn_limit

    async def get_turns(self, conversation_id: UUID) -> list[ConversationTurn]:
        async with await AsyncConnection.connect(self.database_url, autocommit=True) as connection:
            cursor = await connection.execute(
                """
                SELECT turn_number, user_message, assistant_reply
                FROM conversation_turns
                WHERE conversation_id = %s
                ORDER BY turn_number DESC
                LIMIT %s
                """,
                (conversation_id, self.history_turn_limit),
            )
            rows = await cursor.fetchall()
        return [ConversationTurn(number, message.decode(), reply.decode()) for number, message, reply in reversed(rows)]

    async def append_turn(self, conversation_id: UUID, turn_number: int, message: str, reply: str) -> bool:
        async with await AsyncConnection.connect(self.database_url, autocommit=True) as connection:
            cursor = await connection.execute(
                """
                INSERT INTO conversation_turns (conversation_id, turn_number, user_message, assistant_reply)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (conversation_id, turn_number) DO NOTHING
                """,
                (conversation_id, turn_number, message.encode(), reply.encode()),
            )
            return cursor.rowcount == 1
