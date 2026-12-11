from fastapi.testclient import TestClient

from src.api import main as api


def test_root():
    client = TestClient(api.app)

    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "message": "Customer Churn Prediction API",
        "status": "online"
    }

# TEST HEALTH

def test_health_model_loaded(monkeypatch):
    monkeypatch.setattr(api, "model", object())

    client = TestClient(api.app)
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "model_loaded": True
    }


def test_health_model_not_loaded(monkeypatch):
    monkeypatch.setattr(api, "model", None)

    client = TestClient(api.app)
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "unavailable",
        "model_loaded": False
    }


# TEST PREDICT

def test_predict_success(monkeypatch):
    import numpy as np

    class FakeModel:
        def predict(self, data):
            assert len(data) == 1
            return np.array([1])

        def predict_proba(self, data):
            return np.array([[0.25, 0.75]])

    monkeypatch.setattr(api, "model", FakeModel())

    client = TestClient(api.app)

    customer = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 75.50,
        "TotalCharges": 906.00
    }

    response = client.post("/predict", json=customer)

    assert response.status_code == 200
    assert response.json() == {
        "prediction": 1,
        "churn": True,
        "churn_label": "Churn",
        "churn_probability": 0.75
    }


# Modelo no disponible:

def test_predict_model_not_loaded(monkeypatch):
    monkeypatch.setattr(api, "model", None)

    client = TestClient(api.app)

    customer = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 75.50,
        "TotalCharges": 906.00
    }

    response = client.post("/predict", json=customer)

    assert response.status_code == 503
    assert response.json() == {
        "detail": "Modelo no disponible"
    }


# validar entradas incorrectas:
def test_predict_invalid_customer(monkeypatch):
    class FakeModel:
        def predict(self, data):
            raise AssertionError(
                "El modelo no debería ejecutarse con datos inválidos"
            )

    monkeypatch.setattr(api, "model", FakeModel())

    client = TestClient(api.app)

    customer = {
        "gender": "Female",
        "SeniorCitizen": 2,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 75.50,
        "TotalCharges": 906.00
    }

    response = client.post("/predict", json=customer)

    assert response.status_code == 422



def test_predict_internal_error(monkeypatch):
    class FakeModel:
        def predict(self, data):
            raise ValueError("Error simulado del modelo")

    monkeypatch.setattr(api, "model", FakeModel())

    client = TestClient(api.app)

    customer = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 75.50,
        "TotalCharges": 906.00
    }

    response = client.post("/predict", json=customer)

    assert response.status_code == 500
    assert response.json() == {
        "detail": "Error durante la predicción: Error simulado del modelo"
    }



def test_lifespan_loads_model(monkeypatch):
    fake_model = object()

    monkeypatch.setattr(api, "model", None)
    monkeypatch.setattr(
        api.mlflow,
        "set_tracking_uri",
        lambda uri: None
    )
    monkeypatch.setattr(
        api.mlflow.sklearn,
        "load_model",
        lambda uri: fake_model
    )

    with TestClient(api.app):
        assert api.model is fake_model



