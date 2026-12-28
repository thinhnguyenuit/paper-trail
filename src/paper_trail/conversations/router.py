from fastapi import APIRouter, HTTPException

from paper_trail.auth.dependencies import CurrentUserDep
from paper_trail.conversations.exceptions import ConversationConflict, ConversationNotFound
from paper_trail.conversations.schema import ChatResponse, ErrorResponse, Message
from paper_trail.conversations.service import handle_conversation
from paper_trail.dependencies import AIClientDep, ConversationRepositoryDep

router = APIRouter(tags=["Conversations"])


@router.post(
    "",
    summary="Start or continue a conversation",
    max_body_size=256 * 1024,
    responses={
        401: {"model": ErrorResponse, "description": "Authentication required"},
        404: {"model": ErrorResponse, "description": "Conversation not found"},
        409: {"model": ErrorResponse, "description": "Conversation changed; retry the request"},
        413: {"description": "Request exceeds 256 KiB"},
        502: {"model": ErrorResponse, "description": "Invalid model response"},
        503: {"model": ErrorResponse, "description": "Model unavailable"},
        504: {"model": ErrorResponse, "description": "Model request timed out"},
    },
)
async def chat(
    message: Message,
    current_user: CurrentUserDep,
    ai_client: AIClientDep,
    repository: ConversationRepositoryDep,
) -> ChatResponse:
    try:
        return await handle_conversation(message, ai_client, repository, current_user.subject)
    except ConversationNotFound as exc:
        raise HTTPException(status_code=404, detail="Conversation not found") from exc
    except ConversationConflict as exc:
        raise HTTPException(status_code=409, detail="Conversation changed; retry the request") from exc
