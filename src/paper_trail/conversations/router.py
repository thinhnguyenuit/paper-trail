from fastapi import APIRouter

from paper_trail.conversations.schema import ChatResponse, Message
from paper_trail.conversations.service import handle_conversation
from paper_trail.dependencies import AIClientDep

router = APIRouter()


@router.post("")
async def chat(message: Message, ai_client: AIClientDep) -> ChatResponse:
    response = await handle_conversation(message.msg, ai_client)
    return ChatResponse(reply=response)
