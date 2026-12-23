from enum import StrEnum
from typing import Literal, TypedDict


class AIProvider(StrEnum):
    ollama = "ollama"
    openai = "openai"


class ChatMessage(TypedDict):
    role: Literal["user", "assistant"]
    content: str
