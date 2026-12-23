from typing import Protocol
from uuid import UUID


class ConversationRepository(Protocol):
    async def get_turns(self, conversation_id: UUID) -> list[tuple[str, str]]:
        """Return (user message, assistant reply) pairs in order, or an empty list for an unknown ID."""
        ...

    async def append_turn(self, conversation_id: UUID, turn_number: int, message: str, reply: str) -> bool:
        """Atomically save the completed turn, or return False if its zero-based turn number is already taken."""
        ...
