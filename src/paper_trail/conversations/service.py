from dataclasses import dataclass
from uuid import UUID, uuid4

from paper_trail.conversations.context import ContextBudget, TokenCounter, select_conversation_context
from paper_trail.conversations.exceptions import ConversationConflict, ConversationNotFound
from paper_trail.conversations.repository import ConversationRepository
from paper_trail.conversations.schema import ChatResponse, Message
from paper_trail.integrations.llm.client import AIClient
from paper_trail.integrations.llm.schema import ChatMessage


@dataclass(frozen=True, slots=True)
class PendingTurn:
    conversation_id: UUID
    owner_id: str
    number: int
    message: Message
    history: list[ChatMessage]


async def prepare_turn(
    message: Message,
    repository: ConversationRepository,
    owner_id: str,
    *,
    context_budget: ContextBudget | None = None,
    token_counter: TokenCounter | None = None,
) -> PendingTurn:
    conversation_id = message.conversation_id
    if conversation_id is None:
        conversation_id = uuid4()
        turns = []
    else:
        turns = await repository.get_turns(conversation_id, owner_id)
        if not turns:
            raise ConversationNotFound

    budget = ContextBudget() if context_budget is None else context_budget
    selection = select_conversation_context(turns, message.msg, budget, counter=token_counter)
    # Compute next_turn from persisted turns, never from truncated selection length.
    next_turn = turns[-1].number + 1 if turns else 0
    return PendingTurn(conversation_id, owner_id, next_turn, message, selection.history)


async def save_turn(turn: PendingTurn, reply: str, repository: ConversationRepository) -> ChatResponse:
    # Save only completed turns. A concurrent request may have already used this turn number.
    saved = await repository.append_turn(turn.conversation_id, turn.owner_id, turn.number, turn.message.msg, reply)
    if not saved:
        raise ConversationConflict

    return ChatResponse(reply=reply, conversation_id=turn.conversation_id)


async def handle_conversation(
    message: Message,
    client: AIClient,
    repository: ConversationRepository,
    owner_id: str,
    *,
    context_budget: ContextBudget | None = None,
    token_counter: TokenCounter | None = None,
) -> ChatResponse:
    turn = await prepare_turn(
        message,
        repository,
        owner_id,
        context_budget=context_budget,
        token_counter=token_counter,
    )
    reply = await client.chat(turn.history, model=message.model)
    return await save_turn(turn, reply, repository)
