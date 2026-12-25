from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx2
import pytest
from fastapi.testclient import TestClient
from openai import APIConnectionError, APIError, APITimeoutError

from paper_trail.app import api
from paper_trail.config import Settings, get_settings


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    config = Settings(
        conversation_db_path=tmp_path / "chat.db",
        history_turn_limit=2,
        provider_key="private-key",
        provider_url="http://example.local/v1",
        llm_timeout_seconds=15,
        llm_max_retries=1,
    )
    monkeypatch.setitem(api.dependency_overrides, get_settings, lambda: config)
    return config


def test_resources_and_history_window(settings: Settings) -> None:
    assert "private-key" not in repr(settings)
    with patch("paper_trail.dependencies.AsyncOpenAI") as factory:
        sdk = factory.return_value.__aenter__.return_value
        create = sdk.responses.create = AsyncMock(return_value=SimpleNamespace(status="completed", output_text="ok"))
        with TestClient(api) as client:
            assert settings.conversation_db_path.exists()
            conversation_id = None
            for msg in ("one", "two", "three", "four", "five"):
                model = "another-model" if msg == "five" else "test-model"
                response = client.post(
                    "/v1/chat", json={"msg": msg, "model": model, "conversation_id": conversation_id}
                )
                assert response.status_code == 200
                conversation_id = response.json()["conversation_id"]
            factory.assert_called_once_with(
                base_url="http://example.local/v1", api_key="private-key", timeout=15, max_retries=1
            )
            assert [call.kwargs["model"] for call in create.await_args_list] == ["test-model"] * 4 + ["another-model"]
            create.assert_awaited_with(
                model="another-model",
                input=[
                    {"role": "user", "content": "three"},
                    {"role": "assistant", "content": "ok"},
                    {"role": "user", "content": "four"},
                    {"role": "assistant", "content": "ok"},
                    {"role": "user", "content": "five"},
                ],
            )
        factory.return_value.__aexit__.assert_awaited_once()


request = httpx2.Request("POST", "http://example.local/v1/responses")


@pytest.mark.parametrize(
    ("failure", "status"),
    [
        (SimpleNamespace(status="incomplete", output_text="partial"), 502),
        (SimpleNamespace(status="completed", output_text="  "), 502),
        (APIError("private error", request, body=None), 502),
        (APIConnectionError(request=request), 503),
        (APITimeoutError(request=request), 504),
    ],
)
def test_failed_responses_are_not_saved(settings: Settings, failure: object, status: int) -> None:
    sdk = MagicMock()
    success = SimpleNamespace(status="completed", output_text="ok")
    sdk.responses.create = AsyncMock(side_effect=[success, failure, success])
    with patch("paper_trail.dependencies.AsyncOpenAI") as factory:
        factory.return_value.__aenter__.return_value = sdk
        with TestClient(api) as client:
            first = client.post("/v1/chat", json={"msg": "one", "model": "test-model"})
            conversation_id = first.json()["conversation_id"]
            failed = client.post(
                "/v1/chat", json={"msg": "two", "model": "test-model", "conversation_id": conversation_id}
            )
            assert failed.status_code == status
            assert "private" not in failed.text
            retry = client.post(
                "/v1/chat", json={"msg": "retry", "model": "test-model", "conversation_id": conversation_id}
            )
            assert retry.status_code == 200
            sdk.responses.create.assert_awaited_with(
                model="test-model",
                input=[
                    {"role": "user", "content": "one"},
                    {"role": "assistant", "content": "ok"},
                    {"role": "user", "content": "retry"},
                ],
            )


def test_settings_defaults_without_env_file(monkeypatch: pytest.MonkeyPatch) -> None:
    for field in Settings.model_fields:
        monkeypatch.delenv(field.upper(), raising=False)
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert str(settings.provider_url) == "http://localhost:11434/v1"
    assert settings.provider_key.get_secret_value() == "provider_key"
    assert settings.history_turn_limit == 20
    assert settings.llm_timeout_seconds == 60
    assert settings.llm_max_retries == 0


def test_get_settings_is_cached() -> None:
    get_settings.cache_clear()
    assert get_settings() is get_settings()
    get_settings.cache_clear()
