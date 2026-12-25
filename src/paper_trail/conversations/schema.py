from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")

    msg: str = Field(min_length=1, max_length=16_000, pattern=r"\S")
    model: str = Field(min_length=1, pattern=r"\S")
    conversation_id: UUID | None = None


class ChatResponse(BaseModel):
    reply: str
    conversation_id: UUID


class ErrorResponse(BaseModel):
    detail: str
