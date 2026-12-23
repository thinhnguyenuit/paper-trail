from typing import Annotated

from fastapi import Depends

from paper_trail.config import Settings, get_settings
from paper_trail.conversations.repository import ConversationRepository
from paper_trail.conversations.sqlite_repository import SQLiteConversationRepository
from paper_trail.integrations.llm.client import AIClient, get_llm_provider

AIClientDep = Annotated[AIClient, Depends(get_llm_provider, scope="lifespan")]


def get_conversation_repository(settings: Annotated[Settings, Depends(get_settings)]) -> ConversationRepository:
    return SQLiteConversationRepository(settings.conversation_db_path)


ConversationRepositoryDep = Annotated[ConversationRepository, Depends(get_conversation_repository)]
