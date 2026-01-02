import sys
import os
from pathlib import Path

# Add the parent directory to the Python path
current_dir = Path(__file__).parent
parent_dir = current_dir.parent
sys.path.insert(0, str(parent_dir))

import pytest
from fastapi.testclient import TestClient
from app.main import app

# Create client in a fixture or function instead of module level
@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client

def test_root(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()

def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "timestamp" in data

def test_predict(client):
    test_data = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2
    }
    
    response = client.post("/predict", json=test_data)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert "confidence" in data
    assert data["confidence"] > 0

def test_batch_predict(client):
    test_data = {
        "samples": [
            {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2
            },
            {
                "sepal_length": 6.2,
                "sepal_width": 2.9,
                "petal_length": 4.3,
                "petal_width": 1.3
            }
        ]
    }
    
    response = client.post("/batch_predict", json=test_data)
    assert response.status_code == 200
    data = response.json()
    assert len(data["predictions"]) == 2

def test_model_info(client):
    response = client.get("/model-info")
    assert response.status_code == 200
    data = response.json()
    assert "accuracy" in data
    assert "feature_names" in data

def test_metrics(client):
    response = client.get("/metrics")
    assert response.status_code == 200
    # Prometheus metrics endpoint should return text
    assert response.headers["Content-Type"] == "text/plain; version=0.0.4; charset=utf-8"