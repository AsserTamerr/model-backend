from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

def test_single_model_prediction():
    response = client.post("/predict", json={
        "model": "Random Forest",
        "input": [3, 0, 25, 7.25, 2, 1, 1, 75]
    })
    assert response.status_code == 200
    data = response.json()
    assert data["model"] == "Random Forest"
    assert isinstance(data["survived"], bool)
    assert isinstance(data["probability"], float)

def test_invalid_model():
    response = client.post("/predict", json={
        "model": "XGBoost",
        "input": [3, 0, 25, 7.25, 2, 1, 1, 75]
    })
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert isinstance(detail, list)
    assert "msg" in detail[0]
    assert "Random Forest" in detail[0]["msg"]

def test_multi_model_prediction():
    response = client.post(
        "/predict-multi",
        json={
            "models": ["Random Forest", "SVM"],
            "input": [3, 0, 25, 7.25, 2, 1, 1, 75]
        },
        headers={"user-type": "logged_in"}  # 👈 note lowercase header key
    )
    assert response.status_code == 200
    results = response.json()["results"]
    assert len(results) == 2
    for r in results:
        assert "model" in r
        assert "probability" in r
        assert isinstance(r["probability"], float)

def test_multi_model_prediction_unauthorized():
    response = client.post(
        "/predict-multi",
        json={
            "models": ["Random Forest", "SVM"],
            "input": [3, 0, 25, 7.25, 2, 1, 1, 75]
        }
    )
    assert response.status_code == 403
    assert response.json()["detail"] == "Only logged-in users can use multi-model prediction."
