import asyncio
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from paper_trail.app import api
from paper_trail.config import Settings, get_settings
from paper_trail.dependencies import get_ai_client
from paper_trail.integrations.llm.exceptions import LLMUnavailable
from paper_trail.integrations.llm.schema import ChatMessage


@pytest.fixture
def chat_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    settings = Settings(conversation_db_path=tmp_path / "conversations.sqlite3")
    model = AsyncMock()
    model.chat.return_value = "Hello back!"
    monkeypatch.setitem(api.dependency_overrides, get_settings, lambda: settings)
    monkeypatch.setitem(api.dependency_overrides, get_ai_client, lambda: model)
    return model.chat


@pytest.fixture
def client(chat_model: AsyncMock) -> Iterator[TestClient]:
    with TestClient(api) as client:
        yield client


def test_chat_continues_with_persisted_history(chat_model: AsyncMock) -> None:
    with TestClient(api) as client:
        first = client.post("/v1/chat", json={"msg": "Hi there", "model": "test-model"})

    assert first.status_code == 200
    conversation_id = first.json()["conversation_id"]
    assert UUID(conversation_id).version == 4
    assert first.json()["reply"] == "Hello back!"
    chat_model.assert_awaited_once_with([{"role": "user", "content": "Hi there"}], model="test-model")

    chat_model.return_value = "Yes."
    with TestClient(api) as client:
        second = client.post(
            "/v1/chat", json={"msg": "Remember me?", "model": "another-model", "conversation_id": conversation_id}
        )
        assert second.status_code == 200
        assert second.json() == {"reply": "Yes.", "conversation_id": conversation_id}
        chat_model.assert_awaited_with(
            [
                {"role": "user", "content": "Hi there"},
                {"role": "assistant", "content": "Hello back!"},
                {"role": "user", "content": "Remember me?"},
            ],
            model="another-model",
        )

        separate = client.post("/v1/chat", json={"msg": "New conversation", "model": "test-model"})
        assert separate.status_code == 200
        assert separate.json()["conversation_id"] != conversation_id
        chat_model.assert_awaited_with([{"role": "user", "content": "New conversation"}], model="test-model")


def test_chat_endpoint_validates_payload(client: TestClient) -> None:
    response = client.post("/v1/chat", json={})

    assert response.status_code == 422


def test_chat_rejects_unknown_conversation(client: TestClient, chat_model: AsyncMock) -> None:
    response = client.post(
        "/v1/chat", json={"msg": "Follow-up", "model": "test-model", "conversation_id": str(uuid4())}
    )

    assert response.status_code == 404
    chat_model.assert_not_awaited()


def test_chat_does_not_persist_failed_turn(client: TestClient, chat_model: AsyncMock) -> None:
    first = client.post("/v1/chat", json={"msg": "Hi there", "model": "test-model"})
    conversation_id = first.json()["conversation_id"]
    chat_model.side_effect = LLMUnavailable()
    failed = client.post(
        "/v1/chat", json={"msg": "Failed turn", "model": "test-model", "conversation_id": conversation_id}
    )
    assert failed.status_code == 503

    chat_model.side_effect = None
    retry = client.post("/v1/chat", json={"msg": "Retry", "model": "test-model", "conversation_id": conversation_id})

    assert retry.status_code == 200
    chat_model.assert_awaited_with(
        [
            {"role": "user", "content": "Hi there"},
            {"role": "assistant", "content": "Hello back!"},
            {"role": "user", "content": "Retry"},
        ],
        model="test-model",
    )


def test_chat_rejects_concurrent_turn_with_stale_history(client: TestClient, chat_model: AsyncMock) -> None:
    first = client.post("/v1/chat", json={"msg": "Hi there", "model": "test-model"})
    conversation_id = first.json()["conversation_id"]
    both_requests_have_loaded_history = asyncio.Barrier(2)

    async def reply(history: list[ChatMessage], *, model: str) -> str:
        await asyncio.wait_for(both_requests_have_loaded_history.wait(), timeout=5)
        return f"Reply to {history[-1]['content']}"

    chat_model.side_effect = reply
    with ThreadPoolExecutor(max_workers=2) as executor:
        first_followup = executor.submit(
            client.post,
            "/v1/chat",
            json={"msg": "Follow-up A", "model": "test-model", "conversation_id": conversation_id},
        )
        second_followup = executor.submit(
            client.post,
            "/v1/chat",
            json={"msg": "Follow-up B", "model": "test-model", "conversation_id": conversation_id},
        )
        responses = [first_followup.result(), second_followup.result()]

    assert sorted(response.status_code for response in responses) == [200, 409]
    accepted = "Follow-up A" if responses[0].status_code == 200 else "Follow-up B"

    chat_model.side_effect = None
    retry = client.post("/v1/chat", json={"msg": "Retry", "model": "test-model", "conversation_id": conversation_id})
    assert retry.status_code == 200
    chat_model.assert_awaited_with(
        [
            {"role": "user", "content": "Hi there"},
            {"role": "assistant", "content": "Hello back!"},
            {"role": "user", "content": accepted},
            {"role": "assistant", "content": f"Reply to {accepted}"},
            {"role": "user", "content": "Retry"},
        ],
        model="test-model",
    )
