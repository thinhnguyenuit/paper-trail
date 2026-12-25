from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends
from openai import AsyncOpenAI

from paper_trail.config import Settings, get_settings
from paper_trail.conversations.repository import ConversationRepository
from paper_trail.conversations.sqlite_repository import SQLiteConversationRepository
from paper_trail.integrations.llm.client import AIClient
from paper_trail.integrations.llm.openai import OpenAIClient

SettingsDep = Annotated[Settings, Depends(get_settings, scope="lifespan")]


async def get_ai_client(settings: SettingsDep) -> AsyncIterator[AIClient]:
    async with AsyncOpenAI(
        base_url=str(settings.provider_url),
        api_key=settings.provider_key.get_secret_value(),
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    ) as client:
        yield OpenAIClient(client)


def get_conversation_repository(settings: SettingsDep) -> ConversationRepository:
    repository = SQLiteConversationRepository(settings.conversation_db_path, settings.history_turn_limit)
    repository.initialize()
    return repository


AIClientDep = Annotated[AIClient, Depends(get_ai_client, scope="lifespan")]
ConversationRepositoryDep = Annotated[ConversationRepository, Depends(get_conversation_repository, scope="lifespan")]
