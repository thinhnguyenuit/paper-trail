from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from paper_trail.app import api


def test_invalid_chat_requests(api_client: TestClient) -> None:
    with patch("paper_trail.conversations.router.handle_conversation") as handle:
        for payload in (
            {"msg": ""},
            {"msg": "  \n\t"},
            {"msg": "x" * 16_001},
            {"msg": "continue", "conversationId": str(uuid4())},
            {"msg": "continue", "conversation_id": "invalid"},
        ):
            assert api_client.post("/v1/chat", json=payload).status_code == 422
        assert api_client.post("/v1/chat", json={"msg": "x" * 262_144}).status_code == 413
        handle.assert_not_awaited()


def test_openapi_contract() -> None:
    paths = api.openapi()["paths"]
    chat = paths["/v1/chat"]["post"]["responses"]
    assert {"200", "404", "409", "413", "422", "502", "503", "504"} <= chat.keys()
    health = paths["/health"]["get"]["responses"]["200"]
    assert health["content"]["application/json"]["schema"]
