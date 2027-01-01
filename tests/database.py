"""Direct database access for seeding and inspecting rows outside repository visibility rules."""

from datetime import datetime
from uuid import UUID

import sqlalchemy as sa

from paper_trail.conversations.postgres_repository import PostgresConversationRepository
from paper_trail.conversations.repository import ConversationRepository
from paper_trail.db.schema import conversation_turns_table as turns


def _engine(repository: ConversationRepository) -> sa.Engine:
    assert isinstance(repository, PostgresConversationRepository)
    url = repository.database.engine.url
    if url.get_backend_name() == "sqlite":
        url = url.set(drivername="sqlite")
    return sa.create_engine(url, poolclass=sa.NullPool)


def insert_legacy_unowned_turn(
    repository: ConversationRepository, conversation_id: UUID, turn_number: int, user_message: str, assistant_reply: str
) -> None:
    with _engine(repository).begin() as connection:
        connection.execute(
            turns.insert().values(
                conversation_id=conversation_id,
                turn_number=turn_number,
                owner_id=None,
                user_message=user_message.encode(),
                assistant_reply=assistant_reply.encode(),
            )
        )


def fetch_raw_rows(repository: ConversationRepository, conversation_id: UUID) -> list[tuple[int, str | None, str, str]]:
    query = (
        sa.select(turns.c.turn_number, turns.c.owner_id, turns.c.user_message, turns.c.assistant_reply)
        .where(turns.c.conversation_id == conversation_id)
        .order_by(turns.c.turn_number)
    )
    with _engine(repository).connect() as connection:
        return [(n, owner, msg.decode(), reply.decode()) for n, owner, msg, reply in connection.execute(query)]


def set_turn_expires_at(
    repository: ConversationRepository, conversation_id: UUID, turn_number: int, expires_at: datetime | None
) -> None:
    with _engine(repository).begin() as connection:
        connection.execute(
            turns.update()
            .where(turns.c.conversation_id == conversation_id, turns.c.turn_number == turn_number)
            .values(expires_at=expires_at)
        )


def count_rows(repository: ConversationRepository, conversation_id: UUID) -> int:
    query = sa.select(sa.func.count()).select_from(turns).where(turns.c.conversation_id == conversation_id)
    with _engine(repository).connect() as connection:
        return connection.execute(query).scalar_one()
