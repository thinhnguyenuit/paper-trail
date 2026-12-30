from dataclasses import dataclass
from datetime import datetime
from typing import Protocol
from uuid import UUID


@dataclass(frozen=True, slots=True)
class ConversationTurn:
    number: int
    user_message: str
    assistant_reply: str


class ConversationRepository(Protocol):
    async def get_turns(self, conversation_id: UUID, owner_id: str) -> list[ConversationTurn]:
        """Return recent non-expired turns owned by owner_id in chronological order, or empty if unknown/unowned."""
        ...

    async def append_turn(
        self, conversation_id: UUID, owner_id: str, turn_number: int, message: str, reply: str
    ) -> bool:
        """Atomically save the completed turn for owner_id, or return False on conflict or ownership mismatch."""
        ...

    async def delete_conversation(self, conversation_id: UUID, owner_id: str) -> int:
        """Hard-delete all turns for conversation_id owned by owner_id, returning the deleted row count."""
        ...

    async def delete_owner_conversations(self, owner_id: str) -> int:
        """Hard-delete all turns owned by owner_id, returning the deleted row count."""
        ...

    async def purge_expired_turns(self, now: datetime | None = None) -> int:
        """Hard-delete all turns whose retention deadline has elapsed as of now, returning the deleted row count."""
        ...
