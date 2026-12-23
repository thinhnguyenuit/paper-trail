import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from paper_trail.config import Settings, get_settings
from paper_trail.integrations.llm.client import OllamaOpenAI, get_llm_provider
from paper_trail.integrations.llm.schema import AIProvider, ChatMessage


def test_ollama_openai_uses_configured_model() -> None:
    mock_client = MagicMock()
    mock_client.responses.create = AsyncMock(return_value=SimpleNamespace(output_text="hello world"))

    provider = OllamaOpenAI(client=mock_client, model="custom-model:7b")
    result = asyncio.run(provider.chat("ping"))

    assert result == "hello world"
    mock_client.responses.create.assert_awaited_once_with(model="custom-model:7b", input="ping")


def test_ollama_openai_passes_ordered_chat_history() -> None:
    mock_client = MagicMock()
    mock_client.responses.create = AsyncMock(return_value=SimpleNamespace(output_text="yes"))
    provider = OllamaOpenAI(client=mock_client, model="custom-model:7b")

    history: list[ChatMessage] = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "Remember me?"},
    ]
    result = asyncio.run(provider.chat(history))

    assert result == "yes"
    mock_client.responses.create.assert_awaited_once_with(model="custom-model:7b", input=history)


def test_get_llm_provider_yields_ollama_and_closes_client() -> None:
    custom_settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider=AIProvider.ollama,
        ollama_url="http://example.local:11434/v1",
        ollama_key="test-key",
        ollama_model="test-model:3b",
    )
    mock_openai_instance = MagicMock()
    mock_openai_instance.close = AsyncMock()

    async def run() -> None:
        with (
            patch("paper_trail.integrations.llm.client.get_settings", return_value=custom_settings),
            patch(
                "paper_trail.integrations.llm.client.AsyncOpenAI",
                return_value=mock_openai_instance,
            ) as mock_openai_cls,
        ):
            gen = get_llm_provider()
            provider = await anext(gen)
            assert isinstance(provider, OllamaOpenAI)
            assert provider.client is mock_openai_instance
            assert provider.model == "test-model:3b"
            mock_openai_cls.assert_called_once_with(
                base_url="http://example.local:11434/v1",
                api_key="test-key",
            )
            with pytest.raises(StopAsyncIteration):
                await anext(gen)

    asyncio.run(run())
    mock_openai_instance.close.assert_awaited_once()


def test_get_llm_provider_raises_for_unsupported_provider() -> None:
    unsupported_settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider=AIProvider.openai,
    )

    async def run() -> Any:
        with patch("paper_trail.integrations.llm.client.get_settings", return_value=unsupported_settings):
            gen = get_llm_provider()
            return await anext(gen)

    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        asyncio.run(run())


def test_settings_defaults_without_env_file(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OLLAMA_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_URL", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)

    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.llm_provider == AIProvider.ollama
    assert settings.ollama_url == "http://localhost:11434/v1"
    assert settings.ollama_key == "ollama"
    assert settings.ollama_model == "ornith-1.5:9b"


def test_get_settings_is_cached() -> None:
    get_settings.cache_clear()
    first = get_settings()
    second = get_settings()
    assert first is second
    get_settings.cache_clear()
