from pathlib import Path

import sqlalchemy as sa

from paper_trail.conversations.postgres_repository import PostgresConversationRepository
from paper_trail.db.engine import Database
from paper_trail.db.schema import conversation_turns_table


class SQLiteConversationRepository(PostgresConversationRepository):
    def __init__(self, path: Path, history_turn_limit: int, retention_days: int = 30) -> None:
        url = f"sqlite:///{path}"
        super().__init__(Database(url), history_turn_limit, retention_days)
        engine = sa.create_engine(url, poolclass=sa.NullPool)
        conversation_turns_table.create(engine)
