from uuid import UUID

from pydantic import BaseModel


class Message(BaseModel):
    msg: str
    conversation_id: UUID | None = None


class ChatResponse(BaseModel):
    reply: str
    conversation_id: UUID
