from datetime import UTC, datetime, timedelta
from uuid import UUID

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql, sqlite

from paper_trail.conversations.repository import ConversationTurn
from paper_trail.db.engine import Database
from paper_trail.db.schema import conversation_turns_table as turns


def _visible(conversation_id: UUID, owner_id: str, now: datetime) -> sa.ColumnElement[bool]:
    return sa.and_(
        turns.c.conversation_id == conversation_id,
        turns.c.owner_id == owner_id,
        sa.or_(turns.c.expires_at.is_(None), turns.c.expires_at > now),
    )


class PostgresConversationRepository:
    def __init__(self, database: Database, history_turn_limit: int, retention_days: int = 30) -> None:
        self.database = database
        self.history_turn_limit = history_turn_limit
        self.retention_days = retention_days

    async def get_turns(self, conversation_id: UUID, owner_id: str) -> list[ConversationTurn]:
        query = (
            sa.select(turns.c.turn_number, turns.c.user_message, turns.c.assistant_reply)
            .where(_visible(conversation_id, owner_id, datetime.now(UTC)))
            .order_by(turns.c.turn_number.desc())
            .limit(self.history_turn_limit)
        )
        async with self.database.sessions() as session:
            rows = (await session.execute(query)).all()
        return [ConversationTurn(number, message.decode(), reply.decode()) for number, message, reply in reversed(rows)]

    async def append_turn(
        self, conversation_id: UUID, owner_id: str, turn_number: int, message: str, reply: str
    ) -> bool:
        now = datetime.now(UTC)
        values = {
            "conversation_id": conversation_id,
            "turn_number": turn_number,
            "owner_id": owner_id,
            "user_message": message.encode(),
            "assistant_reply": reply.encode(),
            "created_at": now,
            "expires_at": now + timedelta(days=self.retention_days),
        }
        insert = sqlite.insert if self.database.engine.dialect.name == "sqlite" else postgresql.insert
        statement = insert(turns).on_conflict_do_nothing(index_elements=turns.primary_key.columns)
        if turn_number == 0:
            statement = statement.values(values)
        else:
            # Check ownership and expiry atomically with the append.
            existing = sa.select(1).select_from(turns).where(_visible(conversation_id, owner_id, now))
            source = sa.select(*(sa.literal(value, turns.c[key].type) for key, value in values.items()))
            statement = statement.from_select(list(values), source.where(existing.exists()))
        async with self.database.sessions.begin() as session:
            return (await session.scalar(statement.returning(turns.c.turn_number))) is not None

    async def _delete(self, condition: sa.ColumnElement[bool]) -> int:
        async with self.database.sessions.begin() as session:
            result = await session.execute(turns.delete().where(condition))
            assert isinstance(result, sa.CursorResult)
            return result.rowcount

    async def delete_conversation(self, conversation_id: UUID, owner_id: str) -> int:
        return await self._delete(sa.and_(turns.c.conversation_id == conversation_id, turns.c.owner_id == owner_id))

    async def delete_owner_conversations(self, owner_id: str) -> int:
        return await self._delete(turns.c.owner_id == owner_id)

    async def purge_expired_turns(self, now: datetime | None = None) -> int:
        current = datetime.now(UTC) if now is None else now
        cutoff = current.replace(tzinfo=UTC) if current.tzinfo is None else current.astimezone(UTC)
        return await self._delete(turns.c.expires_at <= cutoff)
