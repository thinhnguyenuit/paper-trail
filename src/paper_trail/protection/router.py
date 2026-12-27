from uuid import UUID

from fastapi import APIRouter, HTTPException

from paper_trail.auth.dependencies import CurrentUserDep
from paper_trail.conversations.exceptions import ConversationNotFound
from paper_trail.conversations.schema import ErrorResponse
from paper_trail.dependencies import DataRetentionServiceDep
from paper_trail.protection.schema import DeletionSummary

router = APIRouter(tags=["Data Protection"])


@router.delete(
    "/{conversation_id}",
    summary="Delete a conversation and any associated indexed data",
    responses={
        401: {"model": ErrorResponse, "description": "Authentication required"},
        404: {"model": ErrorResponse, "description": "Conversation not found"},
    },
)
async def delete_conversation(
    conversation_id: UUID,
    current_user: CurrentUserDep,
    retention_service: DataRetentionServiceDep,
) -> DeletionSummary:
    try:
        return await retention_service.delete_conversation(conversation_id, current_user.subject)
    except ConversationNotFound as exc:
        raise HTTPException(status_code=404, detail="Conversation not found") from exc


@router.delete(
    "",
    summary="Delete all conversations and associated indexed data for the authenticated user",
    responses={
        401: {"model": ErrorResponse, "description": "Authentication required"},
    },
)
async def delete_owner_conversations(
    current_user: CurrentUserDep,
    retention_service: DataRetentionServiceDep,
) -> DeletionSummary:
    return await retention_service.delete_owner_data(current_user.subject)
