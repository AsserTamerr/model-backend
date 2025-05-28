from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

def test_single_model_prediction():
    response = client.post("/predict", json={"model": "SVM", "input": [1.0, 2.0]})
    assert response.status_code == 200
    assert "SVM prediction" in response.json()["prediction"][0]

def test_invalid_model():
    response = client.post("/predict", json={"model": "XGBoost", "input": [1.0, 2.0]})
    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid model selected." 

def test_multi_model_prediction():
    response = client.post(
        "/predict-multi",
        json={"models": ["SVM", "Random Forest"], "input": [1.0, 2.0]},
        headers={"X-User-Type": "logged_in"}
    )
    assert response.status_code == 200
    results = response.json()["results"]
    assert len(results) == 2
    assert any("SVM prediction" in r["prediction"][0] for r in results)
    assert any("RF prediction" in r["prediction"][0] for r in results)

def test_multi_model_prediction_unauthorized():
    response = client.post(
        "/predict-multi",
        json={"models": ["SVM", "Random Forest"], "input": [1.0, 2.0]}
    )
    assert response.status_code == 403
    assert response.json()["detail"] == "Only logged-in users can use multi-model prediction."