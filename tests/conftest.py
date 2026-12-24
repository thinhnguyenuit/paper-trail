from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from paper_trail.app import api
from paper_trail.config import Settings, get_settings


@pytest.fixture
def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    settings = Settings(conversation_db_path=tmp_path / "test.db")
    monkeypatch.setitem(api.dependency_overrides, get_settings, lambda: settings)
    with TestClient(api) as client:
        yield client
