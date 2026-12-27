import asyncio
import socket
from os import getenv
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr

from paper_trail.config import Settings
from paper_trail.conversations.exceptions import ConversationConflict
from paper_trail.conversations.repository import ConversationRepository, ConversationTurn
from paper_trail.conversations.schema import Message
from paper_trail.conversations.service import prepare_turn, save_turn
from paper_trail.dependencies import get_conversation_repository
from tests.sqlite_repository import SQLiteConversationRepository


@pytest.fixture(params=["sqlite", "postgres"])
async def repository(
    request: pytest.FixtureRequest, sqlite_repository: SQLiteConversationRepository
) -> ConversationRepository:
    if request.param == "postgres":
        postgres_url = request.getfixturevalue("postgres_url")
        settings = Settings(database_url=SecretStr(postgres_url), history_turn_limit=2)
        return await get_conversation_repository(settings)
    return sqlite_repository


@pytest.mark.anyio
async def test_conversation_history(repository: ConversationRepository) -> None:
    first = await prepare_turn(Message(msg="Hi there 👋\x00", model="test-model"), repository)
    assert first.conversation_id.version == 4
    assert first.history == [{"role": "user", "content": first.message.msg}]
    assert await repository.get_turns(first.conversation_id) == []
    response = await save_turn(first, "Hello!", repository)
    assert response.reply == "Hello!"
    assert response.conversation_id == first.conversation_id
    assert await repository.get_turns(first.conversation_id) == [ConversationTurn(0, first.message.msg, "Hello!")]

    for msg in ("second", "third"):
        turn = await prepare_turn(
            Message(msg=msg, model="another-model", conversation_id=first.conversation_id), repository
        )
        await save_turn(turn, f"Reply to {msg}", repository)

    follow_up = await prepare_turn(
        Message(msg="fourth", model="another-model", conversation_id=first.conversation_id), repository
    )
    assert follow_up.number == 3
    assert follow_up.history == [
        {"role": "user", "content": "second"},
        {"role": "assistant", "content": "Reply to second"},
        {"role": "user", "content": "third"},
        {"role": "assistant", "content": "Reply to third"},
        {"role": "user", "content": "fourth"},
    ]
    assert await repository.get_turns(uuid4()) == []


@pytest.mark.anyio
async def test_concurrent_turn_with_stale_history(repository: ConversationRepository) -> None:
    first = await prepare_turn(Message(msg="Hi there", model="test-model"), repository)
    await save_turn(first, "Hello!", repository)
    turns = await asyncio.gather(
        *(
            prepare_turn(Message(msg=msg, model="test-model", conversation_id=first.conversation_id), repository)
            for msg in ("Follow-up A", "Follow-up B")
        )
    )
    assert turns[0].number == turns[1].number == 1

    async def save(turn_index: int) -> bool:
        try:
            await save_turn(turns[turn_index], "Reply", repository)
        except ConversationConflict:
            return False
        return True

    accepted = await asyncio.gather(save(0), save(1))
    assert accepted.count(True) == 1
    assert await repository.get_turns(first.conversation_id) == [
        ConversationTurn(0, "Hi there", "Hello!"),
        ConversationTurn(1, turns[accepted.index(True)].message.msg, "Reply"),
    ]


def test_chat_rejects_unknown_conversation(api_client: TestClient) -> None:
    response = api_client.post(
        "/v1/chat", json={"msg": "Follow-up", "model": "test-model", "conversation_id": str(uuid4())}
    )
    assert response.status_code == 404


def test_chat_does_not_persist_failed_turn(
    sqlite_api: FastAPI, sqlite_repository: SQLiteConversationRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    conversation_id = uuid4()
    assert asyncio.run(sqlite_repository.append_turn(conversation_id, 0, "Hi there", "Hello!"))
    # Hold a real loopback port without listening so the SDK gets a connection refusal.
    with socket.socket() as upstream:
        upstream.bind(("127.0.0.1", 0))
        monkeypatch.setenv("PROVIDER_URL", f"http://127.0.0.1:{upstream.getsockname()[1]}/v1")
        monkeypatch.setenv("NO_PROXY", "127.0.0.1")
        monkeypatch.setenv("LLM_MAX_RETRIES", "0")
        with TestClient(sqlite_api) as client:
            response = client.post(
                "/v1/chat", json={"msg": "Follow-up", "model": "test-model", "conversation_id": str(conversation_id)}
            )
    assert response.status_code == 503
    assert response.json() == {"detail": "Model unavailable"}
    assert asyncio.run(sqlite_repository.get_turns(conversation_id)) == [ConversationTurn(0, "Hi there", "Hello!")]


def test_live_chat(
    sqlite_api: FastAPI, sqlite_repository: SQLiteConversationRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = getenv("TEST_LLM_MODEL")
    if not model:
        pytest.skip("Set TEST_LLM_MODEL to exercise a real Responses API provider")
    monkeypatch.setenv("PROVIDER_URL", getenv("TEST_PROVIDER_URL", "http://localhost:11434/v1"))
    monkeypatch.setenv("PROVIDER_KEY", getenv("TEST_PROVIDER_KEY", "provider_key"))

    first_message = "Say hello in one short sentence."
    second_message = "Say goodbye in one short sentence."
    with TestClient(sqlite_api) as client:
        first = client.post("/v1/chat", json={"msg": first_message, "model": model})
        assert first.status_code == 200, first.text
        conversation_id = first.json()["conversation_id"]
        second = client.post(
            "/v1/chat", json={"msg": second_message, "model": model, "conversation_id": conversation_id}
        )
    assert second.status_code == 200, second.text
    assert second.json()["conversation_id"] == conversation_id
    assert asyncio.run(sqlite_repository.get_turns(UUID(conversation_id))) == [
        ConversationTurn(0, first_message, first.json()["reply"]),
        ConversationTurn(1, second_message, second.json()["reply"]),
    ]
