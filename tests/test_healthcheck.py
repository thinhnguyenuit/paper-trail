from fastapi.testclient import TestClient

from paper_trail.app import api

client = TestClient(api)


def test_healthcheck() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"200": "Healthy"}
