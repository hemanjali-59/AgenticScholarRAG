
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from backend import main
from backend.core.config import settings


@pytest.fixture
def client():
    with TestClient(main.app) as test_client:
        yield test_client


@pytest.fixture
def mock_services(monkeypatch):
    qdrant = Mock()
    ollama = Mock()

    qdrant.health_check.return_value = True
    ollama.health_check.return_value = True
    ollama.model_exists.return_value = True

    ollama.list_models.return_value = [
        "qwen3:1.7b",
        "qwen3:4b",
    ]

    monkeypatch.setattr(
        main,
        "get_qdrant_service",
        lambda: qdrant,
    )

    monkeypatch.setattr(
        main,
        "get_ollama_service",
        lambda: ollama,
    )

    return qdrant, ollama


def test_root(client):
    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert data["name"] == settings.app_name
    assert data["version"] == settings.app_version
    assert data["status"] == "running"


def test_liveness(client):
    response = client.get("/health/live")

    assert response.status_code == 200
    assert response.json() == {"status": "alive"}


def test_readiness_healthy(client, mock_services):
    response = client.get("/health/ready")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "ready"
    assert data["services"]["qdrant"] is True
    assert data["services"]["ollama"] is True
    assert data["services"]["default_model_available"] is True


def test_readiness_qdrant_unavailable(
    client, mock_services
):
    qdrant, _ = mock_services

    qdrant.health_check.return_value = False

    response = client.get("/health/ready")

    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"
    assert response.json()["services"]["qdrant"] is False


def test_readiness_ollama_unavailable(
    client, mock_services
):
    _, ollama = mock_services

    ollama.health_check.return_value = False

    response = client.get("/health/ready")

    assert response.status_code == 503
    assert response.json()["services"]["ollama"] is False
    assert response.json()["services"]["default_model_available"] is False

    ollama.model_exists.assert_not_called()


def test_readiness_model_unavailable(
    client, mock_services
):
    _, ollama = mock_services

    ollama.model_exists.return_value = False

    response = client.get("/health/ready")

    assert response.status_code == 503
    assert response.json()["services"]["default_model_available"] is False


def test_readiness_recovery(client, mock_services):
    qdrant, _ = mock_services

    qdrant.health_check.return_value = False

    response = client.get("/health/ready")
    assert response.status_code == 503

    qdrant.health_check.return_value = True

    response = client.get("/health/ready")
    assert response.status_code == 200


def test_list_models(client, mock_services):
    response = client.get("/api/v1/models")

    assert response.status_code == 200

    data = response.json()

    assert data["default_model"] == settings.ollama_model
    assert "qwen3:1.7b" in data["available_models"]
    assert "qwen3:4b" in data["available_models"]
    assert data["total_models"] == 2


def test_list_models_service_failure(
    client, mock_services
):
    _, ollama = mock_services

    ollama.list_models.side_effect = ConnectionError(
        "Ollama is unavailable"
    )

    response = client.get("/api/v1/models")

    assert response.status_code == 503
    assert response.json()["detail"] == "Ollama is unavailable"
