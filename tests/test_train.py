import joblib
import pandas as pd

from src.models.train import (
    load_data,
    build_pipeline,
    evaluate_model
)






from pathlib import Path
from contextlib import nullcontext
from types import SimpleNamespace

import src.models.train as train




def test_load_data():
    df = load_data()

    assert "customerID" not in df.columns
    assert "Churn" in df.columns
    assert pd.api.types.is_numeric_dtype(df["TotalCharges"])
    assert set(df["Churn"].dropna().unique()) == {0, 1}
    assert df["TotalCharges"].isna().sum() == 11
    assert df["Churn"].isna().sum() == 0
    assert set(df["Churn"].unique()) == {0, 1}


def test_build_pipeline():
    X = pd.DataFrame({
        "tenure": [1, 12, 24, 36, 48, 60],
        "MonthlyCharges": [30, 40, 50, 60, 70, 80],
        "Contract": [
            "Month-to-month",
            "One year",
            "Two year",
            "Month-to-month",
            "One year",
            "Two year"
        ]
    })

    y = pd.Series([0, 0, 1, 0, 1, 1])

    model = build_pipeline(X)
    model.fit(X, y)

    predictions = model.predict(X)

    assert len(predictions) == len(y)
    assert set(predictions).issubset({0, 1})

    # Comprobar que admite categorías no vistas durante el entrenamiento.
    new_customer = pd.DataFrame({
        "tenure": [18],
        "MonthlyCharges": [55],
        "Contract": ["New contract"]
    })

    prediction = model.predict(new_customer)

    assert prediction.shape == (1,)


def test_evaluate_model():
    X = pd.DataFrame({
        "tenure": [1, 12, 24, 36, 48, 60, 8, 30],
        "MonthlyCharges": [30, 40, 50, 60, 70, 80, 35, 55],
        "Contract": [
            "Month-to-month",
            "One year",
            "Two year",
            "Month-to-month",
            "One year",
            "Two year",
            "Month-to-month",
            "One year"
        ]
    })

    y = pd.Series([0, 0, 1, 0, 1, 1, 0, 1])

    model = build_pipeline(X)
    model.fit(X, y)

    metrics, report, cm = evaluate_model(model, X, y)

    expected_metrics = {
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc"
    }

    assert set(metrics.keys()) == expected_metrics
    assert all(0 <= value <= 1 for value in metrics.values())
    assert isinstance(report, str)
    assert cm.shape == (2, 2)
    assert cm.sum() == len(y)


def test_model_serialization(tmp_path):
    X = pd.DataFrame({
        "tenure": [1, 12, 24, 36, 48, 60],
        "MonthlyCharges": [30, 40, 50, 60, 70, 80],
        "Contract": [
            "Month-to-month",
            "One year",
            "Two year",
            "Month-to-month",
            "One year",
            "Two year"
        ]
    })

    y = pd.Series([0, 0, 1, 0, 1, 1])

    model = build_pipeline(X)
    model.fit(X, y)

    predictions_original = model.predict(X)

    model_path = tmp_path / "test_model.joblib"
    joblib.dump(model, model_path)

    loaded_model = joblib.load(model_path)

    predictions_loaded = loaded_model.predict(X)

    assert model_path.exists()
    assert list(predictions_original) == list(predictions_loaded)





def test_main(monkeypatch, tmp_path):
    # Datos sintéticos: 40 clientes, 20 de cada clase.
    df = pd.DataFrame({
        "tenure": list(range(1, 21)) + list(range(30, 50)),
        "MonthlyCharges": (
            [30 + i for i in range(20)] +
            [70 + i for i in range(20)]
        ),
        "Contract": (
            ["Month-to-month"] * 20 +
            ["Two year"] * 20
        ),
        "Churn": [0] * 20 + [1] * 20
    })

    # Sustituir la carga real de datos por los datos de prueba.
    monkeypatch.setattr(train, "load_data", lambda: df.copy())

    # Guardar el modelo en una carpeta temporal.
    model_dir = tmp_path / "models"
    monkeypatch.setattr(train, "MODEL_PATH", model_dir)

    # Registrar las llamadas simuladas a MLflow.
    calls = {
        "params": None,
        "tags": None,
        "metrics": None,
        "artifacts": [],
        "model": None
    }

    monkeypatch.setattr(
        train.mlflow,
        "set_tracking_uri",
        lambda uri: None
    )

    monkeypatch.setattr(
        train.mlflow,
        "set_experiment",
        lambda name: None
    )

    monkeypatch.setattr(
        train.mlflow,
        "start_run",
        lambda **kwargs: nullcontext()
    )

    monkeypatch.setattr(
        train.mlflow,
        "log_params",
        lambda params: calls.update(params=params)
    )

    monkeypatch.setattr(
        train.mlflow,
        "set_tags",
        lambda tags: calls.update(tags=tags)
    )

    monkeypatch.setattr(
        train.mlflow,
        "log_metrics",
        lambda metrics: calls.update(metrics=metrics)
    )

    def fake_log_artifact(path, artifact_path):
        assert Path(path).exists()
        calls["artifacts"].append(
            (Path(path).name, artifact_path)
        )

    monkeypatch.setattr(
        train.mlflow,
        "log_artifact",
        fake_log_artifact
    )

    monkeypatch.setattr(
        train.mlflow.sklearn,
        "log_model",
        lambda **kwargs: calls.update(model=kwargs)
    )

    monkeypatch.setattr(
        train.mlflow,
        "active_run",
        lambda: SimpleNamespace(
            info=SimpleNamespace(run_id="test-run-123")
        )
    )

    # Ejecutar el flujo completo.
    train.main()

    # Comprobar el modelo guardado.
    model_file = model_dir / "logistic_regression.joblib"

    assert model_file.exists()

    loaded_model = joblib.load(model_file)

    predictions = loaded_model.predict(
        df.drop(columns=["Churn"]).iloc[:5]
    )

    assert len(predictions) == 5

    # Comprobar el registro simulado en MLflow.
    assert calls["params"]["algorithm"] == "LogisticRegression"
    assert calls["tags"]["project"] == "customer-churn"
    assert set(calls["metrics"].keys()) == {
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc"
    }

    assert len(calls["artifacts"]) == 2
    assert calls["model"]["name"] == "customer-churn-pipeline"
    assert calls["model"]["serialization_format"] == "pickle"
