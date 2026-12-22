from collections.abc import AsyncIterator
from typing import Protocol

from openai import AsyncOpenAI

from paper_trail.config import get_settings
from paper_trail.integrations.llm.schema import AIProvider


class AIClient(Protocol):
    async def chat(self, message: str) -> str: ...


class OllamaOpenAI:
    def __init__(self, client: AsyncOpenAI, model: str) -> None:
        self.client = client
        self.model = model

    async def chat(self, message: str) -> str:
        response = await self.client.responses.create(model=self.model, input=message)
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
