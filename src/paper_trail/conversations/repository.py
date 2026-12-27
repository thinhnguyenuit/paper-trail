from dataclasses import dataclass
from typing import Protocol
from uuid import UUID


@dataclass(frozen=True, slots=True)
class ConversationTurn:
    number: int
    user_message: str
    assistant_reply: str


class ConversationRepository(Protocol):
    async def get_turns(self, conversation_id: UUID, owner_id: str) -> list[ConversationTurn]:
        """Return recent turns owned by owner_id in chronological order, or an empty list if unknown or unowned."""
        ...

    async def append_turn(
        self, conversation_id: UUID, owner_id: str, turn_number: int, message: str, reply: str
    ) -> bool:
        """Atomically save the completed turn for owner_id, or return False on conflict or ownership mismatch."""
        ...
