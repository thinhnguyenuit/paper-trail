from dataclasses import dataclass
from typing import Protocol
from uuid import UUID


@dataclass(frozen=True, slots=True)
class ConversationTurn:
    number: int
    user_message: str
    assistant_reply: str


class ConversationRepository(Protocol):
    async def get_turns(self, conversation_id: UUID) -> list[ConversationTurn]:
        """Return recent turns in chronological order, or an empty list for an unknown ID."""
        ...

    async def append_turn(self, conversation_id: UUID, turn_number: int, message: str, reply: str) -> bool:
        """Atomically save the completed turn, or return False if its zero-based turn number is already taken."""
        ...
