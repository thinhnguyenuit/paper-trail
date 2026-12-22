from pydantic import BaseModel


class Message(BaseModel):
    msg: str


class ChatResponse(BaseModel):
    reply: str
