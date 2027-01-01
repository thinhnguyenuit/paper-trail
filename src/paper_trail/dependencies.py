from collections.abc import AsyncIterator, Sequence
from typing import Annotated

from fastapi import Depends
from openai import AsyncOpenAI

from paper_trail.config import Settings, get_settings
from paper_trail.conversations.context import ContextBudget
from paper_trail.conversations.postgres_repository import PostgresConversationRepository
from paper_trail.conversations.repository import ConversationRepository
from paper_trail.db.engine import Database
from paper_trail.integrations.llm.client import AIClient
from paper_trail.integrations.llm.openai import OpenAIClient
from paper_trail.limits.controller import PostgresResourceLimiter, ResourceLimiter
from paper_trail.protection.service import DataRetentionService, DeletionTarget

SettingsDep = Annotated[Settings, Depends(get_settings, scope="lifespan")]


async def get_database(settings: SettingsDep) -> AsyncIterator[Database]:
    database = Database(settings.database_url.get_secret_value())
    try:
        yield database
    finally:
        await database.engine.dispose()


DatabaseDep = Annotated[Database, Depends(get_database, scope="lifespan")]


def get_context_budget(settings: SettingsDep) -> ContextBudget:
    return settings.context_budget


async def get_ai_client(settings: SettingsDep) -> AsyncIterator[AIClient]:
    async with AsyncOpenAI(
        base_url=str(settings.provider_url),
        api_key=settings.provider_key.get_secret_value(),
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    ) as client:
        yield OpenAIClient(client)


async def get_conversation_repository(settings: SettingsDep, database: DatabaseDep) -> ConversationRepository:
    return PostgresConversationRepository(
        database,
        settings.history_turn_limit,
        retention_days=settings.message_retention_days,
    )


def get_resource_limiter(settings: SettingsDep, database: DatabaseDep) -> ResourceLimiter:
    return PostgresResourceLimiter(
        database,
        user_quota_requests=settings.user_quota_requests,
        user_quota_window_seconds=settings.user_quota_window_seconds,
        max_concurrent_inferences=settings.max_concurrent_inferences,
        inference_queue_timeout_seconds=settings.inference_queue_timeout_seconds,
        retry_after_seconds=settings.retry_after_seconds,
        inference_lease_ttl_seconds=settings.inference_lease_ttl_seconds,
    )


def get_deletion_targets() -> Sequence[DeletionTarget]:
    return ()


AIClientDep = Annotated[AIClient, Depends(get_ai_client, scope="lifespan")]
ContextBudgetDep = Annotated[ContextBudget, Depends(get_context_budget, scope="lifespan")]
ConversationRepositoryDep = Annotated[ConversationRepository, Depends(get_conversation_repository, scope="lifespan")]
ResourceLimiterDep = Annotated[ResourceLimiter, Depends(get_resource_limiter, scope="lifespan")]
DeletionTargetsDep = Annotated[Sequence[DeletionTarget], Depends(get_deletion_targets, scope="lifespan")]


def get_retention_service(
    repository: ConversationRepositoryDep,
    deletion_targets: DeletionTargetsDep,
) -> DataRetentionService:
    return DataRetentionService(repository, extra_targets=deletion_targets)


DataRetentionServiceDep = Annotated[DataRetentionService, Depends(get_retention_service, scope="lifespan")]
