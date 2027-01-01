import asyncio
from collections.abc import Sequence
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError

from paper_trail.config import Settings
from paper_trail.conversations.context import (
    MESSAGE_OVERHEAD_TOKENS,
    ApproxTokenCounter,
    ContextBudget,
    select_conversation_context,
)
from paper_trail.conversations.exceptions import ConversationConflict, PromptTooLargeError
from paper_trail.conversations.repository import ConversationRepository, ConversationTurn
from paper_trail.conversations.schema import Message
from paper_trail.conversations.service import handle_conversation, prepare_turn, save_turn
from paper_trail.db.engine import Database
from paper_trail.dependencies import get_ai_client, get_context_budget, get_conversation_repository
from paper_trail.integrations.llm.schema import ChatMessage
from tests.conftest import make_auth_headers
from tests.sqlite_repository import SQLiteConversationRepository


class _CharTokenCounter:
    """Exact 1-token-per-character counter for deterministic boundary tests."""

    def count_tokens(self, text: str) -> int:
        return len(text)


class _RecordingAIClient:
    def __init__(self, reply: str = "OK") -> None:
        self.reply = reply
        self.calls: list[list[ChatMessage]] = []

    async def chat(self, messages: Sequence[ChatMessage], *, model: str) -> str:
        self.calls.append(list(messages))
        return f"{self.reply} ({model})"


@pytest.fixture(params=["sqlite", "postgres"])
async def full_history_repository(request: pytest.FixtureRequest, tmp_path: Path) -> ConversationRepository:
    if request.param == "postgres":
        url = request.getfixturevalue("postgres_url")
        settings = Settings(database_url=SecretStr(url), history_turn_limit=10)
        return await get_conversation_repository(settings, Database(settings.database_url.get_secret_value()))
    return SQLiteConversationRepository(tmp_path / "full_history.sqlite3", history_turn_limit=10)


# ---------------------------------------------------------------------------
# Token Counter & Budget Validation
# ---------------------------------------------------------------------------


def test_approx_token_counter() -> None:
    counter = ApproxTokenCounter()
    assert counter.count_tokens("") == 0
    assert counter.count_tokens("a") == 1
    assert counter.count_tokens("abcd") == 1
    assert counter.count_tokens("abcde") == 2
    assert counter.count_tokens("a" * 8) == 2
    # Multi-byte UTF-8: "👋" is 4 bytes (1 token); "ééé" is 6 bytes (2 tokens).
    assert counter.count_tokens("👋") == 1
    assert counter.count_tokens("ééé") == 2
    assert counter.count_tokens("deterministic text") == counter.count_tokens("deterministic text")


def test_context_budget_validation() -> None:
    default_budget = ContextBudget()
    assert default_budget.context_window_tokens == 8192
    assert default_budget.system_instructions_tokens == 512
    assert default_budget.retrieved_passages_tokens == 1024
    assert default_budget.model_output_tokens == 1024
    assert default_budget.available_conversation_tokens == 5632

    zero_reserved = ContextBudget(
        context_window_tokens=100,
        system_instructions_tokens=0,
        retrieved_passages_tokens=0,
        model_output_tokens=20,
    )
    assert zero_reserved.available_conversation_tokens == 80

    with pytest.raises(ValueError, match="context_window_tokens"):
        ContextBudget(context_window_tokens=0)
    with pytest.raises(ValueError, match="system_instructions_tokens"):
        ContextBudget(context_window_tokens=100, system_instructions_tokens=-1, model_output_tokens=10)
    with pytest.raises(ValueError, match="retrieved_passages_tokens"):
        ContextBudget(context_window_tokens=100, retrieved_passages_tokens=-1, model_output_tokens=10)
    with pytest.raises(ValueError, match="model_output_tokens"):
        ContextBudget(context_window_tokens=100, model_output_tokens=0)
    with pytest.raises(ValueError, match="must be less than context_window_tokens"):
        ContextBudget(
            context_window_tokens=100,
            system_instructions_tokens=40,
            retrieved_passages_tokens=30,
            model_output_tokens=30,
        )
    with pytest.raises(ValueError, match="must be less than context_window_tokens"):
        ContextBudget(
            context_window_tokens=100,
            system_instructions_tokens=50,
            retrieved_passages_tokens=40,
            model_output_tokens=30,
        )


def test_settings_context_budget_validation_and_dependency() -> None:
    settings = Settings(
        database_url=SecretStr("postgresql://user:pass@localhost/db"),
        context_window_tokens=4096,
        system_instructions_token_budget=256,
        retrieved_passages_token_budget=512,
        model_output_token_budget=512,
        _env_file=None,  # type: ignore[call-arg]
    )
    budget = get_context_budget(settings)
    assert budget == settings.context_budget
    assert budget == ContextBudget(
        context_window_tokens=4096,
        system_instructions_tokens=256,
        retrieved_passages_tokens=512,
        model_output_tokens=512,
    )
    assert budget.available_conversation_tokens == 2816

    for invalid_kwargs in (
        {"context_window_tokens": 0},
        {"system_instructions_token_budget": -1},
        {"retrieved_passages_token_budget": -1},
        {"model_output_token_budget": 0},
        {
            "context_window_tokens": 200,
            "system_instructions_token_budget": 50,
            "retrieved_passages_token_budget": 50,
            "model_output_token_budget": 100,
        },
        {
            "context_window_tokens": 200,
            "system_instructions_token_budget": 100,
            "retrieved_passages_token_budget": 100,
            "model_output_token_budget": 50,
        },
    ):
        with pytest.raises(ValidationError):
            Settings.model_validate(
                {"database_url": "postgresql://user:pass@localhost/db", **invalid_kwargs},
            )


# ---------------------------------------------------------------------------
# Complete-Turn Selection, Truncation & Reserved Slots
# ---------------------------------------------------------------------------


def test_select_context_includes_complete_recent_turns_and_never_splits_turn() -> None:
    counter = _CharTokenCounter()
    # Turn 0: (4+10) + (4+10) = 28 tokens
    # Turn 1: (4+10) + (4+10) = 28 tokens
    # Current message: 4+6 = 10 tokens
    # Budget available for conversation = 45 -> fits current (10) + Turn 1 (28) = 38.
    # Remaining after Turn 1 is 7 tokens; Turn 0's user_message alone is 14 > 7,
    # let's test an exact split boundary:
    # Turn 0: user="123456" (10 tokens), assistant="1234567890" (14 tokens) -> total 24 tokens
    # Turn 1: user="abcd" (8 tokens), assistant="efgh" (8 tokens) -> total 16 tokens
    # Current: "hi" (6 tokens)
    # Available = 34 -> current (6) + Turn 1 (16) = 22 -> 12 tokens left.
    # Turn 0's user_message alone (10 tokens) would fit in 12 tokens,
    # but Turn 0 as a complete turn (24 tokens) does NOT fit and must be dropped entirely.
    turns = [
        ConversationTurn(0, "123456", "1234567890"),
        ConversationTurn(1, "abcd", "efgh"),
    ]
    budget = ContextBudget(
        context_window_tokens=100,
        system_instructions_tokens=16,
        retrieved_passages_tokens=20,
        model_output_tokens=30,
    )
    assert budget.available_conversation_tokens == 34

    result = select_conversation_context(turns, "hi", budget, counter=counter)
    assert result.included_turns == 1
    assert result.dropped_turns == 1
    assert result.history == [
        {"role": "user", "content": "abcd"},
        {"role": "assistant", "content": "efgh"},
        {"role": "user", "content": "hi"},
    ]
    assert result.estimated_input_tokens == (
        (MESSAGE_OVERHEAD_TOKENS + 4) + (MESSAGE_OVERHEAD_TOKENS + 4) + (MESSAGE_OVERHEAD_TOKENS + 2)
    )


def test_select_context_stops_at_first_non_fitting_turn_without_skipping() -> None:
    counter = _CharTokenCounter()
    # Turn 0 is tiny (5 + 5 = 10 tokens)
    # Turn 1 is huge (24 + 24 = 48 tokens)
    # Turn 2 is small (6 + 6 = 12 tokens)
    # Current message is 6 tokens.
    # Available = 40 -> current (6) + Turn 2 (12) = 18; Turn 1 (48) does not fit -> STOP!
    # Even though Turn 0 (10) would fit in the remaining 22 tokens, it MUST NOT be pulled in.
    turns = [
        ConversationTurn(0, "a", "b"),
        ConversationTurn(1, "x" * 20, "y" * 20),
        ConversationTurn(2, "hi", "ok"),
    ]
    budget = ContextBudget(
        context_window_tokens=100,
        system_instructions_tokens=10,
        retrieved_passages_tokens=20,
        model_output_tokens=30,
    )

    result = select_conversation_context(turns, "go", budget, counter=counter)
    assert result.included_turns == 1
    assert result.dropped_turns == 2
    assert result.history == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "go"},
    ]


def test_select_context_zero_prior_turns_fit() -> None:
    counter = _CharTokenCounter()
    turns = [
        ConversationTurn(0, "x" * 20, "y" * 20),
        ConversationTurn(1, "x" * 20, "y" * 20),
    ]
    budget = ContextBudget(
        context_window_tokens=60,
        system_instructions_tokens=10,
        retrieved_passages_tokens=10,
        model_output_tokens=20,
    )
    # Available = 20; current = 4 + 5 = 9 fits; Turn 1 = 48 does not fit.
    result = select_conversation_context(turns, "hello", budget, counter=counter)
    assert result.included_turns == 0
    assert result.dropped_turns == 2
    assert result.history == [{"role": "user", "content": "hello"}]
    assert result.estimated_input_tokens == MESSAGE_OVERHEAD_TOKENS + 5


def test_select_context_system_instructions_and_retrieved_passages_reservations() -> None:
    counter = _CharTokenCounter()
    turns = [
        ConversationTurn(0, "aaaa", "bbbb"),  # 8 + 8 = 16 tokens
        ConversationTurn(1, "cccc", "dddd"),  # 8 + 8 = 16 tokens
    ]
    # Window = 100, system_budget = 10, passages_budget = 10, output = 30 -> default available = 50
    budget = ContextBudget(
        context_window_tokens=100,
        system_instructions_tokens=10,
        retrieved_passages_tokens=10,
        model_output_tokens=30,
    )

    # Blank system_instructions and blank retrieved_passages are ignored in history/actuals.
    blank_result = select_conversation_context(
        turns,
        "now",  # 7 tokens
        budget,
        system_instructions="   \n\t ",
        retrieved_passages=("", "   "),
        counter=counter,
    )
    assert blank_result.included_turns == 2
    assert blank_result.dropped_turns == 0
    assert blank_result.history[0]["role"] == "user"

    # Non-blank system_instructions within its 10-token budget (4 + 5 = 9 <= 10) prepends system role.
    within_budget = select_conversation_context(
        turns,
        "now",  # 7 tokens
        budget,
        system_instructions="rules",  # 9 tokens <= 10 reserved
        retrieved_passages=("doc1",),  # 8 tokens <= 10 reserved
        counter=counter,
    )
    assert within_budget.included_turns == 2
    assert within_budget.history[0] == {"role": "system", "content": "rules"}
    assert within_budget.history[-1] == {"role": "user", "content": "now"}
    # Retrieved passages are NOT injected into history (RAG is out of scope).
    assert all("doc1" not in item["content"] for item in within_budget.history)
    assert within_budget.estimated_input_tokens == 9 + 8 + 16 + 16 + 7

    # System instructions exceeding budget (4 + 26 = 30 > 10) reduces remaining from 50 to 30.
    # Current (7) + Turn 1 (16) = 23 <= 30; Turn 0 (16) would be 39 > 30 -> dropped.
    large_system = select_conversation_context(
        turns,
        "now",
        budget,
        system_instructions="s" * 26,
        counter=counter,
    )
    assert large_system.included_turns == 1
    assert large_system.dropped_turns == 1
    assert large_system.history == [
        {"role": "system", "content": "s" * 26},
        {"role": "user", "content": "cccc"},
        {"role": "assistant", "content": "dddd"},
        {"role": "user", "content": "now"},
    ]

    # Retrieved passages exceeding budget (two passages: (4+11) + (4+11) = 30 > 10) reduces remaining to 30.
    large_passages = select_conversation_context(
        turns,
        "now",
        budget,
        retrieved_passages=("p" * 11, "q" * 11),
        counter=counter,
    )
    assert large_passages.included_turns == 1
    assert large_passages.dropped_turns == 1
    assert large_passages.history == [
        {"role": "user", "content": "cccc"},
        {"role": "assistant", "content": "dddd"},
        {"role": "user", "content": "now"},
    ]
    assert large_passages.estimated_input_tokens == 30 + 16 + 7

    # Passages consuming the entire remaining window -> PromptTooLargeError.
    with pytest.raises(PromptTooLargeError):
        select_conversation_context(
            turns,
            "now",
            budget,
            retrieved_passages=("p" * 60,),
            counter=counter,
        )

    # System instructions consuming the entire remaining window -> PromptTooLargeError.
    with pytest.raises(PromptTooLargeError):
        select_conversation_context(
            turns,
            "now",
            budget,
            system_instructions="s" * 60,
            counter=counter,
        )


# ---------------------------------------------------------------------------
# Oversized Prompt Tests (Unit + HTTP)
# ---------------------------------------------------------------------------


def test_select_context_raises_on_oversized_prompt() -> None:
    budget = ContextBudget(
        context_window_tokens=100,
        system_instructions_tokens=10,
        retrieved_passages_tokens=10,
        model_output_tokens=60,
    )
    # Available = 20 tokens; with ApproxTokenCounter, 200 ASCII bytes = 50 + 4 = 54 > 20.
    with pytest.raises(PromptTooLargeError):
        select_conversation_context([], "a" * 200, budget)

    with pytest.raises(PromptTooLargeError):
        select_conversation_context([ConversationTurn(0, "hi", "hello")], "a" * 200, budget)


def test_chat_rejects_oversized_prompt_without_calling_llm_or_persisting(
    sqlite_api: FastAPI,
    sqlite_repository: SQLiteConversationRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_client = _RecordingAIClient()

    def override_ai_client() -> _RecordingAIClient:
        return stub_client

    monkeypatch.setitem(sqlite_api.dependency_overrides, get_ai_client, override_ai_client)
    monkeypatch.setenv("CONTEXT_WINDOW_TOKENS", "100")
    monkeypatch.setenv("SYSTEM_INSTRUCTIONS_TOKEN_BUDGET", "10")
    monkeypatch.setenv("RETRIEVED_PASSAGES_TOKEN_BUDGET", "10")
    monkeypatch.setenv("MODEL_OUTPUT_TOKEN_BUDGET", "50")
    # Remaining budget for conversation = 30 tokens (~104 bytes).
    # Message of 400 chars is well under the 16,000-char schema limit yet exceeds 30 tokens (~104 tokens).
    oversized_msg = "a" * 400
    owner_id = "user-oversized"
    headers = make_auth_headers(owner_id)

    existing_conversation_id = uuid4()
    assert asyncio.run(sqlite_repository.append_turn(existing_conversation_id, owner_id, 0, "hi", "hello"))

    with TestClient(sqlite_api) as client:
        new_conv_resp = client.post(
            "/v1/chat",
            json={"msg": oversized_msg, "model": "test-model"},
            headers=headers,
        )
        follow_up_resp = client.post(
            "/v1/chat",
            json={
                "msg": oversized_msg,
                "model": "test-model",
                "conversation_id": str(existing_conversation_id),
            },
            headers=headers,
        )

    assert new_conv_resp.status_code == 422
    assert new_conv_resp.json() == {"detail": "Message exceeds available context token budget"}
    assert follow_up_resp.status_code == 422
    assert follow_up_resp.json() == {"detail": "Message exceeds available context token budget"}
    assert stub_client.calls == []
    assert asyncio.run(sqlite_repository.get_turns(existing_conversation_id, owner_id)) == [
        ConversationTurn(0, "hi", "hello")
    ]


def test_chat_http_truncates_older_turns_and_preserves_monotonic_turn_numbers(
    sqlite_api: FastAPI,
    sqlite_repository: SQLiteConversationRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_client = _RecordingAIClient(reply="Trimmed reply")

    def override_ai_client() -> _RecordingAIClient:
        return stub_client

    monkeypatch.setitem(sqlite_api.dependency_overrides, get_ai_client, override_ai_client)
    # Available conversation budget = 140 - 10 - 10 - 50 = 70 tokens.
    # Each large turn has 100-char user (29 tokens) + 100-char assistant (29 tokens) = 58 tokens.
    # Follow-up "next" is 5 tokens.
    # Turn 1 (58) + follow-up (5) = 63 <= 70 fits; adding Turn 0 (58) = 121 > 70 drops Turn 0.
    monkeypatch.setenv("CONTEXT_WINDOW_TOKENS", "140")
    monkeypatch.setenv("SYSTEM_INSTRUCTIONS_TOKEN_BUDGET", "10")
    monkeypatch.setenv("RETRIEVED_PASSAGES_TOKEN_BUDGET", "10")
    monkeypatch.setenv("MODEL_OUTPUT_TOKEN_BUDGET", "50")

    owner_id = "user-http-trunc"
    conversation_id = uuid4()
    turn0_msg = "0" * 100
    turn0_reply = "A" * 100
    turn1_msg = "1" * 100
    turn1_reply = "B" * 100
    assert asyncio.run(sqlite_repository.append_turn(conversation_id, owner_id, 0, turn0_msg, turn0_reply))
    assert asyncio.run(sqlite_repository.append_turn(conversation_id, owner_id, 1, turn1_msg, turn1_reply))

    with TestClient(sqlite_api) as client:
        response = client.post(
            "/v1/chat",
            json={"msg": "next", "model": "test-model", "conversation_id": str(conversation_id)},
            headers=make_auth_headers(owner_id),
        )

    assert response.status_code == 200
    assert response.json() == {"reply": "Trimmed reply (test-model)", "conversation_id": str(conversation_id)}
    assert len(stub_client.calls) == 1
    assert stub_client.calls[0] == [
        {"role": "user", "content": turn1_msg},
        {"role": "assistant", "content": turn1_reply},
        {"role": "user", "content": "next"},
    ]
    persisted = asyncio.run(sqlite_repository.get_turns(conversation_id, owner_id))
    assert [turn.number for turn in persisted] == [1, 2]
    assert persisted[-1] == ConversationTurn(2, "next", "Trimmed reply (test-model)")


# ---------------------------------------------------------------------------
# Concurrent Appends After Truncation (SQLite + Postgres)
# ---------------------------------------------------------------------------


async def _seed_three_large_turns(
    repository: ConversationRepository, owner_id: str
) -> tuple[UUID, list[ConversationTurn]]:
    conversation_id = uuid4()
    seeded = [
        ConversationTurn(0, "u0-" + ("a" * 120), "r0-" + ("b" * 120)),
        ConversationTurn(1, "u1-" + ("c" * 120), "r1-" + ("d" * 120)),
        ConversationTurn(2, "u2-" + ("e" * 120), "r2-" + ("f" * 120)),
    ]
    for turn in seeded:
        assert await repository.append_turn(
            conversation_id, owner_id, turn.number, turn.user_message, turn.assistant_reply
        )
    return conversation_id, seeded


@pytest.mark.anyio
async def test_concurrent_appends_after_partial_truncation(full_history_repository: ConversationRepository) -> None:
    owner_id = "user-concurrent-partial"
    conversation_id, seeded = await _seed_three_large_turns(full_history_repository, owner_id)

    # Each seeded turn: user 123 bytes (31 + 4 = 35 tokens) + reply 123 bytes (35 tokens) = 70 tokens.
    # Follow-up message: ~12 bytes (3 + 4 = 7 tokens).
    # Available = 100 -> fits Turn 2 (70) + follow-up (7) = 77; drops Turn 1 and Turn 0!
    tight_budget = ContextBudget(
        context_window_tokens=160,
        system_instructions_tokens=10,
        retrieved_passages_tokens=10,
        model_output_tokens=40,
    )

    pending = await asyncio.gather(
        prepare_turn(
            Message(msg="Follow-up A", model="test-model", conversation_id=conversation_id),
            full_history_repository,
            owner_id,
            context_budget=tight_budget,
        ),
        prepare_turn(
            Message(msg="Follow-up B", model="test-model", conversation_id=conversation_id),
            full_history_repository,
            owner_id,
            context_budget=tight_budget,
        ),
    )

    assert pending[0].number == pending[1].number == 3
    for turn, expected_msg in zip(pending, ("Follow-up A", "Follow-up B"), strict=True):
        assert turn.history == [
            {"role": "user", "content": seeded[2].user_message},
            {"role": "assistant", "content": seeded[2].assistant_reply},
            {"role": "user", "content": expected_msg},
        ]

    async def attempt_save(index: int) -> bool:
        try:
            await save_turn(pending[index], f"Reply {index}", full_history_repository)
        except ConversationConflict:
            return False
        return True

    results = await asyncio.gather(attempt_save(0), attempt_save(1))
    assert results.count(True) == 1
    assert results.count(False) == 1
    winner_index = results.index(True)

    persisted = await full_history_repository.get_turns(conversation_id, owner_id)
    assert [turn.number for turn in persisted] == [0, 1, 2, 3]
    assert persisted[:3] == seeded
    assert persisted[3] == ConversationTurn(3, pending[winner_index].message.msg, f"Reply {winner_index}")


@pytest.mark.anyio
async def test_concurrent_appends_after_full_truncation_all_prior_turns_dropped(
    full_history_repository: ConversationRepository,
) -> None:
    owner_id = "user-concurrent-full-drop"
    conversation_id, seeded = await _seed_three_large_turns(full_history_repository, owner_id)

    # Available = 20 -> fits follow-up (~7 tokens), drops ALL 3 prior turns (each 70 tokens)!
    very_tight_budget = ContextBudget(
        context_window_tokens=80,
        system_instructions_tokens=10,
        retrieved_passages_tokens=10,
        model_output_tokens=40,
    )

    pending = await asyncio.gather(
        prepare_turn(
            Message(msg="Follow-up X", model="test-model", conversation_id=conversation_id),
            full_history_repository,
            owner_id,
            context_budget=very_tight_budget,
        ),
        prepare_turn(
            Message(msg="Follow-up Y", model="test-model", conversation_id=conversation_id),
            full_history_repository,
            owner_id,
            context_budget=very_tight_budget,
        ),
    )

    # Even though zero prior turns fit in history, next_turn MUST still be 3 (never 0!).
    assert pending[0].number == pending[1].number == 3
    assert pending[0].history == [{"role": "user", "content": "Follow-up X"}]
    assert pending[1].history == [{"role": "user", "content": "Follow-up Y"}]

    async def attempt_save(index: int) -> bool:
        try:
            await save_turn(pending[index], f"Reply {index}", full_history_repository)
        except ConversationConflict:
            return False
        return True

    results = await asyncio.gather(attempt_save(0), attempt_save(1))
    assert results.count(True) == 1
    assert results.count(False) == 1
    winner_index = results.index(True)

    persisted = await full_history_repository.get_turns(conversation_id, owner_id)
    assert [turn.number for turn in persisted] == [0, 1, 2, 3]
    assert persisted[:3] == seeded
    assert persisted[3] == ConversationTurn(3, pending[winner_index].message.msg, f"Reply {winner_index}")


@pytest.mark.anyio
async def test_concurrent_appends_after_truncation_with_shared_repository_fixture(
    repository: ConversationRepository,
) -> None:
    """Exercise concurrent truncation safety directly against the shared SQLite + Postgres repository fixture."""
    owner_id = "user-shared-repo-trunc"
    conversation_id, seeded = await _seed_three_large_turns(repository, owner_id)

    tight_budget = ContextBudget(
        context_window_tokens=160,
        system_instructions_tokens=10,
        retrieved_passages_tokens=10,
        model_output_tokens=40,
    )
    pending = await asyncio.gather(
        prepare_turn(
            Message(msg="Race 1", model="test-model", conversation_id=conversation_id),
            repository,
            owner_id,
            context_budget=tight_budget,
        ),
        prepare_turn(
            Message(msg="Race 2", model="test-model", conversation_id=conversation_id),
            repository,
            owner_id,
            context_budget=tight_budget,
        ),
    )
    assert pending[0].number == pending[1].number == 3
    assert pending[0].history == [
        {"role": "user", "content": seeded[2].user_message},
        {"role": "assistant", "content": seeded[2].assistant_reply},
        {"role": "user", "content": "Race 1"},
    ]

    async def attempt_save(index: int) -> bool:
        try:
            await save_turn(pending[index], f"Win {index}", repository)
        except ConversationConflict:
            return False
        return True

    results = await asyncio.gather(attempt_save(0), attempt_save(1))
    assert results.count(True) == 1
    winner_index = results.index(True)

    # Shared fixture has history_turn_limit=2, so the 2 most recent persisted turns are [2, 3].
    recent = await repository.get_turns(conversation_id, owner_id)
    assert [turn.number for turn in recent] == [2, 3]
    assert recent[0] == seeded[2]
    assert recent[1] == ConversationTurn(3, pending[winner_index].message.msg, f"Win {winner_index}")


@pytest.mark.anyio
async def test_handle_conversation_forwards_context_budget_and_counter(
    repository: ConversationRepository,
) -> None:
    owner_id = "user-handle-conv"
    conversation_id, seeded = await _seed_three_large_turns(repository, owner_id)
    client = _RecordingAIClient(reply="Handled")
    budget = ContextBudget(
        context_window_tokens=160,
        system_instructions_tokens=10,
        retrieved_passages_tokens=10,
        model_output_tokens=40,
    )

    response = await handle_conversation(
        Message(msg="Follow-up", model="test-model", conversation_id=conversation_id),
        client,
        repository,
        owner_id,
        context_budget=budget,
        token_counter=ApproxTokenCounter(),
    )
    assert response.conversation_id == conversation_id
    assert response.reply == "Handled (test-model)"
    assert client.calls == [
        [
            {"role": "user", "content": seeded[2].user_message},
            {"role": "assistant", "content": seeded[2].assistant_reply},
            {"role": "user", "content": "Follow-up"},
        ]
    ]
