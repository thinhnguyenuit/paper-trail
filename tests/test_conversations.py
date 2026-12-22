import asyncio

from fastapi.testclient import TestClient

from paper_trail.app import api
from paper_trail.conversations.service import handle_conversation
from paper_trail.integrations.llm.client import get_llm_provider


class FakeAIClient:
    def __init__(self, reply: str = "mocked reply") -> None:
        self.reply = reply
        self.received_messages: list[str] = []

    async def chat(self, message: str) -> str:
        self.received_messages.append(message)
        return self.reply


def test_chat_endpoint_returns_reply() -> None:
    fake_client = FakeAIClient(reply="Hello back!")
    api.dependency_overrides[get_llm_provider] = lambda: fake_client
    try:
        with TestClient(api) as client:
            response = client.post("/v1/chat", json={"msg": "Hi there"})
    finally:
        api.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json() == {"reply": "Hello back!"}
    assert fake_client.received_messages == ["Hi there"]


def test_chat_endpoint_validates_payload() -> None:
    fake_client = FakeAIClient()
    api.dependency_overrides[get_llm_provider] = lambda: fake_client
    try:
        with TestClient(api) as client:
            response = client.post("/v1/chat", json={})
    finally:
        api.dependency_overrides.clear()

    assert response.status_code == 422


def test_handle_conversation_delegates_to_client() -> None:
    fake_client = FakeAIClient(reply="42")
    result = asyncio.run(handle_conversation("What is the answer?", fake_client))

    assert result == "42"
    assert fake_client.received_messages == ["What is the answer?"]
