
import json

from fastapi.testclient import TestClient
from api import app

client = TestClient(app)


def test_health():
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "ok"
    assert data["model"] == "LightGBM"
    assert data["feature_count"] == 20


def test_prediction():
    # Загружаем две контрольные записи
    with open(
        "test_samples.json",
        encoding="utf-8"
    ) as file:
        samples = json.load(file)

    response = client.post(
        "/predict",
        json={"samples": samples}
    )

    assert response.status_code == 200

    result = response.json()

    assert result["count"] == 2
    assert result["predictions"] == ["Attack", "Benign"]
    assert len(result["confidences"]) == 2
