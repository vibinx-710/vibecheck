import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient
import io

@pytest.fixture
def client():
    with patch('app.api.main.load_models') as mock_load:
        with patch('app.api.main.train_models'):
            mock_load.return_value = {
                "scorer": MagicMock(),
                "career": MagicMock(),
                "kmeans": MagicMock(),
                "scaler": MagicMock()
            }
            from app.api.main import app
            return TestClient(app)

def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "version" in data

def test_analyze_no_file(client):
    response = client.post("/analyze", data={"target_role": "DevOps Engineer"})
    assert response.status_code == 422  # Unprocessable Entity

def test_analyze_wrong_file_type(client):
    fake_file = io.BytesIO(b"not a pdf")
    response = client.post(
        "/analyze",
        files={"file": ("resume.txt", fake_file, "text/plain")},
        data={"target_role": "DevOps Engineer"}
    )
    assert response.status_code in [400, 422]
    assert "PDF" in response.json()["detail"]

def test_analyze_no_role(client):
    fake_pdf = io.BytesIO(b"%PDF-1.4 fake pdf content")
    response = client.post(
        "/analyze",
        files={"file": ("resume.pdf", fake_pdf, "application/pdf")},
        data={"target_role": ""}
    )
    assert response.status_code in [400, 422]
