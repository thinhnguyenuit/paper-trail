from collections.abc import Sequence
from typing import Protocol

from paper_trail.integrations.llm.schema import ChatMessage


class AIClient(Protocol):
    async def chat(self, messages: Sequence[ChatMessage], *, model: str) -> str: ...
