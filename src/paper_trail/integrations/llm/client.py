from collections.abc import AsyncIterator
from typing import Protocol

from openai import AsyncOpenAI
from openai.types.responses import ResponseInputParam

from paper_trail.config import get_settings
from paper_trail.integrations.llm.schema import AIProvider, ChatMessage


class AIClient(Protocol):
    async def chat(self, message: str | list[ChatMessage]) -> str: ...


class OllamaOpenAI:
    def __init__(self, client: AsyncOpenAI, model: str) -> None:
        self.client = client
        self.model = model

    async def chat(self, message: str | list[ChatMessage]) -> str:
        response_input: str | ResponseInputParam
        if isinstance(message, str):
            response_input = message
        else:
            response_input = [{"role": item["role"], "content": item["content"]} for item in message]
        response = await self.client.responses.create(model=self.model, input=response_input)
        return response.output_text


async def get_llm_provider() -> AsyncIterator[AIClient]:
    settings = get_settings()
    if settings.llm_provider != AIProvider.ollama:
        raise ValueError(f"Unsupported LLM provider: {settings.llm_provider}")

    client = AsyncOpenAI(base_url=settings.ollama_url, api_key=settings.ollama_key)
    try:
        yield OllamaOpenAI(client, settings.ollama_model)
    finally:
        await client.close()
