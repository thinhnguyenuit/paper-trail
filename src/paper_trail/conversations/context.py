from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from paper_trail.conversations.exceptions import PromptTooLargeError
from paper_trail.conversations.repository import ConversationTurn
from paper_trail.integrations.llm.schema import ChatMessage

MESSAGE_OVERHEAD_TOKENS = 4


class TokenCounter(Protocol):
    def count_tokens(self, text: str) -> int:
        """Return the estimated token count for a piece of text."""
        ...


class ApproxTokenCounter:
    """Deterministic zero-dependency conservative UTF-8 token estimator."""

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return max(1, (len(text.encode("utf-8")) + 3) // 4)


@dataclass(frozen=True, slots=True)
class ContextBudget:
    context_window_tokens: int = 8192
    system_instructions_tokens: int = 512
    retrieved_passages_tokens: int = 1024
    model_output_tokens: int = 1024

    def __post_init__(self) -> None:
        if self.context_window_tokens <= 0:
            raise ValueError("context_window_tokens must be greater than 0")
        if self.system_instructions_tokens < 0:
            raise ValueError("system_instructions_tokens must be non-negative")
        if self.retrieved_passages_tokens < 0:
            raise ValueError("retrieved_passages_tokens must be non-negative")
        if self.model_output_tokens <= 0:
            raise ValueError("model_output_tokens must be greater than 0")
        if self.available_conversation_tokens <= 0:
            raise ValueError(
                "system_instructions_tokens + retrieved_passages_tokens + model_output_tokens "
                "must be less than context_window_tokens"
            )

    @property
    def available_conversation_tokens(self) -> int:
        return (
            self.context_window_tokens
            - self.system_instructions_tokens
            - self.retrieved_passages_tokens
            - self.model_output_tokens
        )


@dataclass(frozen=True, slots=True)
class ContextSelectionResult:
    history: list[ChatMessage]
    included_turns: int
    dropped_turns: int
    estimated_input_tokens: int


def _count_message_tokens(content: str, counter: TokenCounter) -> int:
    return MESSAGE_OVERHEAD_TOKENS + counter.count_tokens(content)


def select_conversation_context(
    turns: Sequence[ConversationTurn],
    current_message: str,
    budget: ContextBudget,
    *,
    system_instructions: str | None = None,
    retrieved_passages: Sequence[str] = (),
    counter: TokenCounter | None = None,
) -> ContextSelectionResult:
    """Select recent complete conversation turns that fit within the token budget."""
    token_counter: TokenCounter = ApproxTokenCounter() if counter is None else counter

    system_message = system_instructions if system_instructions is not None and system_instructions.strip() else None
    actual_system_tokens = _count_message_tokens(system_message, token_counter) if system_message is not None else 0
    actual_passages_tokens = sum(
        _count_message_tokens(passage, token_counter) for passage in retrieved_passages if passage.strip()
    )

    reserved_system = max(budget.system_instructions_tokens, actual_system_tokens)
    reserved_passages = max(budget.retrieved_passages_tokens, actual_passages_tokens)
    remaining_for_conversation = (
        budget.context_window_tokens - reserved_system - reserved_passages - budget.model_output_tokens
    )

    current_msg_tokens = _count_message_tokens(current_message, token_counter)
    if remaining_for_conversation <= 0 or current_msg_tokens > remaining_for_conversation:
        raise PromptTooLargeError("Message exceeds available context token budget")

    selected_reversed: list[ConversationTurn] = []
    used_conversation_tokens = current_msg_tokens
    for turn in reversed(turns):
        turn_tokens = _count_message_tokens(turn.user_message, token_counter) + _count_message_tokens(
            turn.assistant_reply, token_counter
        )
        if used_conversation_tokens + turn_tokens > remaining_for_conversation:
            break
        selected_reversed.append(turn)
        used_conversation_tokens += turn_tokens

    selected_turns = list(reversed(selected_reversed))
    history: list[ChatMessage] = []
    if system_message is not None:
        history.append({"role": "system", "content": system_message})
    for turn in selected_turns:
        history.append({"role": "user", "content": turn.user_message})
        history.append({"role": "assistant", "content": turn.assistant_reply})
    history.append({"role": "user", "content": current_message})

    return ContextSelectionResult(
        history=history,
        included_turns=len(selected_turns),
        dropped_turns=len(turns) - len(selected_turns),
        estimated_input_tokens=actual_system_tokens + actual_passages_tokens + used_conversation_tokens,
    )
