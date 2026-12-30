from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Protocol
from uuid import UUID

from paper_trail.conversations.exceptions import ConversationNotFound
from paper_trail.conversations.repository import ConversationRepository
from paper_trail.protection.schema import DeletionSummary


def _normalize_utc(value: datetime | None) -> datetime:
    current = datetime.now(UTC) if value is None else value
    return current.replace(tzinfo=UTC) if current.tzinfo is None else current.astimezone(UTC)


class DeletionTarget(Protocol):
    """Protocol for downstream stores (such as future document indexes) participating in deletion and retention purges."""

    async def delete_conversation_data(self, conversation_id: UUID, owner_id: str) -> int:
        """Delete entries linked to conversation_id owned by owner_id, returning removed count."""
        ...

    async def delete_owner_data(self, owner_id: str) -> int:
        """Delete all entries owned by owner_id, returning removed count."""
        ...

    async def purge_expired_data(self, now: datetime) -> int:
        """Delete all entries whose retention deadline has elapsed as of now, returning removed count."""
        ...


class DataRetentionService:
    def __init__(
        self,
        repository: ConversationRepository,
        extra_targets: Sequence[DeletionTarget] = (),
    ) -> None:
        self.repository = repository
        self.extra_targets: tuple[DeletionTarget, ...] = tuple(extra_targets)

    async def delete_conversation(self, conversation_id: UUID, owner_id: str) -> DeletionSummary:
        deleted_turns = await self.repository.delete_conversation(conversation_id, owner_id)
        deleted_index_entries = 0
        for target in self.extra_targets:
            deleted_index_entries += await target.delete_conversation_data(conversation_id, owner_id)
        if deleted_turns == 0 and deleted_index_entries == 0:
            raise ConversationNotFound
        return DeletionSummary(deleted_turns=deleted_turns, deleted_index_entries=deleted_index_entries)

    async def delete_owner_data(self, owner_id: str) -> DeletionSummary:
        deleted_turns = await self.repository.delete_owner_conversations(owner_id)
        deleted_index_entries = 0
        for target in self.extra_targets:
            deleted_index_entries += await target.delete_owner_data(owner_id)
        return DeletionSummary(deleted_turns=deleted_turns, deleted_index_entries=deleted_index_entries)

    async def purge_expired(self, now: datetime | None = None) -> DeletionSummary:
        cutoff = _normalize_utc(now)
        deleted_turns = await self.repository.purge_expired_turns(cutoff)
        deleted_index_entries = 0
        for target in self.extra_targets:
            deleted_index_entries += await target.purge_expired_data(cutoff)
        return DeletionSummary(deleted_turns=deleted_turns, deleted_index_entries=deleted_index_entries)
