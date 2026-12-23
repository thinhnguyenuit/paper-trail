from fastapi import APIRouter, HTTPException

from paper_trail.conversations.exceptions import ConversationConflict, ConversationNotFound
from paper_trail.conversations.schema import ChatResponse, Message
from paper_trail.conversations.service import handle_conversation
from paper_trail.dependencies import AIClientDep, ConversationRepositoryDep

router = APIRouter()


@router.post("")
async def chat(message: Message, ai_client: AIClientDep, repository: ConversationRepositoryDep) -> ChatResponse:
    try:
        return await handle_conversation(message, ai_client, repository)
    except ConversationNotFound as exc:
        raise HTTPException(status_code=404, detail="Conversation not found") from exc
    except ConversationConflict as exc:
        raise HTTPException(status_code=409, detail="Conversation changed; retry the request") from exc
