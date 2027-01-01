from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from pytest import MonkeyPatch
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from paper_trail.app import api
from paper_trail.config import get_settings
from paper_trail.healthcheck.readiness import DependencyCheck


def test_one_engine_per_lifespan_across_chat_dependencies_and_readiness(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "sqlite:///:memory:")
    get_settings.cache_clear()
    try:
        with (
            patch("paper_trail.db.engine.create_async_engine", wraps=create_async_engine) as create,
            patch.object(AsyncEngine, "dispose", autospec=True, side_effect=AsyncEngine.dispose) as dispose,
            patch(
                "paper_trail.healthcheck.readiness.check_model_provider",
                AsyncMock(return_value=DependencyCheck(status="ok", latency_ms=0)),
            ),
        ):
            with TestClient(api) as client:
                create.assert_called_once()
                for _ in range(2):
                    assert client.get("/health/ready").status_code == 200
                create.assert_called_once()
                dispose.assert_not_called()
            dispose.assert_awaited_once()
    finally:
        get_settings.cache_clear()
