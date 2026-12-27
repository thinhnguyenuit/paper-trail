from uuid import uuid4

from fastapi.testclient import TestClient

from paper_trail.app import api
from tests.conftest import make_auth_headers


def test_invalid_chat_requests(api_client: TestClient) -> None:
    headers = make_auth_headers()
    for payload in (
        {},
        {"msg": "", "model": "test-model"},
        {"msg": "  \n\t", "model": "test-model"},
        {"msg": "x" * 16_001, "model": "test-model"},
        {"msg": "continue", "model": "test-model", "conversationId": str(uuid4())},
        {"msg": "continue", "model": "test-model", "conversation_id": "invalid"},
        {"msg": "continue"},
        {"msg": "continue", "model": ""},
        {"msg": "continue", "model": "  \n\t"},
    ):
        assert api_client.post("/v1/chat", json=payload, headers=headers).status_code == 422
    assert (
        api_client.post("/v1/chat", json={"msg": "x" * 262_144, "model": "test-model"}, headers=headers).status_code
        == 413
    )


def test_openapi_contract() -> None:
    paths = api.openapi()["paths"]
    chat = paths["/v1/chat"]["post"]["responses"]
    assert {"200", "401", "404", "409", "413", "422", "429", "502", "503", "504"} <= chat.keys()
    assert "Retry-After" in chat["429"]["headers"]
    assert "Retry-After" in chat["503"]["headers"]
    delete_conversation = paths["/v1/conversations/{conversation_id}"]["delete"]["responses"]
    assert {"200", "401", "404", "422"} <= delete_conversation.keys()
    delete_owner = paths["/v1/conversations"]["delete"]["responses"]
    assert {"200", "401"} <= delete_owner.keys()
    health = paths["/health"]["get"]["responses"]["200"]
    assert health["content"]["application/json"]["schema"]
