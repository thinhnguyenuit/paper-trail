import pytest
from fastapi import Request
from openai.types.responses import Response
from pydantic import SecretStr

from paper_trail.app import handle_llm_error
from paper_trail.config import Settings, get_settings
from paper_trail.integrations.llm.exceptions import LLMError, LLMInvalidResponse, LLMTimeout
from paper_trail.integrations.llm.openai import get_completed_reply


@pytest.mark.parametrize(
    ("status", "text"),
    [("completed", "A reply."), ("completed", " \n"), ("incomplete", "Partial reply")],
)
def test_completed_reply(status: str, text: str) -> None:
    response = Response.model_validate(
        {
            "id": "resp_test",
            "created_at": 0,
            "model": "test-model",
            "object": "response",
            "parallel_tool_calls": False,
            "tool_choice": "none",
            "tools": [],
            "status": status,
            "output": [
                {
                    "id": "msg_test",
                    "type": "message",
                    "role": "assistant",
                    "status": status,
                    "content": [{"type": "output_text", "text": text, "annotations": []}],
                }
            ],
        }
    )
    if status == "completed" and text.strip():
        assert get_completed_reply(response) == text
    else:
        with pytest.raises(LLMInvalidResponse):
            get_completed_reply(response)


@pytest.mark.anyio
@pytest.mark.parametrize(("error", "status"), [(LLMInvalidResponse, 502), (LLMTimeout, 504)])
async def test_provider_error_status(error: type[LLMError], status: int) -> None:
    request = Request({"type": "http"})
    response = await handle_llm_error(request, error("private provider detail"))
    assert response.status_code == status
    assert b"private provider detail" not in response.body


def test_settings_defaults_without_env_file(monkeypatch: pytest.MonkeyPatch) -> None:
    for field in Settings.model_fields:
        monkeypatch.delenv(field.upper(), raising=False)
    settings = Settings(database_url=SecretStr("postgresql://user:private-password@localhost/db"), _env_file=None)  # type: ignore[call-arg]
    assert "private-password" not in repr(settings)
    assert str(settings.provider_url) == "http://localhost:11434/v1"
    assert settings.provider_key.get_secret_value() == "provider_key"
    assert settings.approved_provider_hosts == ("localhost", "127.0.0.1")
    assert settings.require_https_for_remote_providers is True
    assert settings.message_retention_days == 30
    assert settings.history_turn_limit == 20
    assert settings.context_window_tokens == 8192
    assert settings.system_instructions_token_budget == 512
    assert settings.retrieved_passages_token_budget == 1024
    assert settings.model_output_token_budget == 1024
    assert settings.llm_timeout_seconds == 60
    assert settings.llm_max_retries == 0
    assert settings.auth_jwks_url is None
    assert settings.auth_jwt_secret is None
    assert settings.auth_issuer is None
    assert settings.auth_audience is None
    assert settings.auth_algorithms == ("RS256", "ES256")
    assert settings.user_quota_requests == 60
    assert settings.user_quota_window_seconds == 60
    assert settings.max_concurrent_inferences == 8
    assert settings.inference_queue_timeout_seconds == 5.0
    assert settings.retry_after_seconds == 5
    assert settings.inference_lease_ttl_seconds == 120


def test_get_settings_is_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://unused")
    get_settings.cache_clear()
    try:
        assert get_settings() is get_settings()
    finally:
        get_settings.cache_clear()
