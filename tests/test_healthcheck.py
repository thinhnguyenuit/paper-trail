from fastapi.testclient import TestClient

from src.paper_trail.main import api

client = TestClient(api)


def test_healthcheck() -> None:
    response = client.get("/v1/healthcheck")
    assert response.status_code == 200
    assert response.json() == {"200": "Healthy"}
