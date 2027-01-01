from fastapi import APIRouter, HTTPException

from paper_trail.auth.dependencies import CurrentUserDep
from paper_trail.conversations.exceptions import ConversationConflict, ConversationNotFound, PromptTooLargeError
from paper_trail.conversations.schema import ChatResponse, ErrorResponse, Message
from paper_trail.conversations.service import handle_conversation
from paper_trail.dependencies import AIClientDep, ContextBudgetDep, ConversationRepositoryDep, ResourceLimiterDep
from paper_trail.limits.exceptions import InferenceCapacityExceeded, UserQuotaExceeded

router = APIRouter(tags=["Conversations"])

_RETRY_AFTER_HEADER = {
    "Retry-After": {
        "description": "Minimum number of seconds to wait before retrying the request.",
        "schema": {"type": "integer", "minimum": 1},
    }
}


@router.post(
    "",
    summary="Start or continue a conversation",
    max_body_size=256 * 1024,
    responses={
        401: {"model": ErrorResponse, "description": "Authentication required"},
        404: {"model": ErrorResponse, "description": "Conversation not found"},
        409: {"model": ErrorResponse, "description": "Conversation changed; retry the request"},
        413: {"description": "Request exceeds 256 KiB"},
        422: {
            "model": ErrorResponse,
            "description": "Invalid request or message exceeds available context token budget",
        },
        429: {
            "model": ErrorResponse,
            "description": "User request quota exceeded; retry after Retry-After seconds",
            "headers": _RETRY_AFTER_HEADER,
        },
        502: {"model": ErrorResponse, "description": "Invalid model response"},
        503: {
            "model": ErrorResponse,
            "description": "Model unavailable or inference capacity saturated; retry after Retry-After when present",
            "headers": _RETRY_AFTER_HEADER,
        },
        504: {"model": ErrorResponse, "description": "Model request timed out"},
    },
)
async def chat(
    message: Message,
    current_user: CurrentUserDep,
    ai_client: AIClientDep,
    repository: ConversationRepositoryDep,
    resource_limiter: ResourceLimiterDep,
    context_budget: ContextBudgetDep,
) -> ChatResponse:
    try:
        async with resource_limiter.acquire(current_user.subject):
            return await handle_conversation(
                message,
                ai_client,
                repository,
                current_user.subject,
                context_budget=context_budget,
            )
    except UserQuotaExceeded as exc:
        raise HTTPException(
            status_code=429,
            detail=exc.detail,
            headers={"Retry-After": str(exc.retry_after_seconds)},
        ) from exc
    except InferenceCapacityExceeded as exc:
        raise HTTPException(
            status_code=503,
            detail=exc.detail,
            headers={"Retry-After": str(exc.retry_after_seconds)},
        ) from exc
    except ConversationNotFound as exc:
        raise HTTPException(status_code=404, detail="Conversation not found") from exc
    except ConversationConflict as exc:
        raise HTTPException(status_code=409, detail="Conversation changed; retry the request") from exc
    except PromptTooLargeError as exc:
        raise HTTPException(status_code=422, detail="Message exceeds available context token budget") from exc
