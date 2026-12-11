
from pathlib import Path
import tempfile

import joblib
import os
import mlflow
import mlflow.sklearn
import pandas as pd
import sklearn

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ==================================================
# CONFIGURACIÓN
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
MODEL_PATH = PROJECT_ROOT / "models"

RANDOM_STATE = 42
TEST_SIZE = 0.20

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT_NAME = "customer-churn-prediction"


# ==================================================
# CARGA Y PREPARACIÓN
# ==================================================

def load_data():

    df = pd.read_csv(DATA_PATH)

    # Eliminar identificador
    df = df.drop(columns=["customerID"])

    # Convertir TotalCharges a numérico
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].str.strip(),
        errors="coerce"
    )

    # Codificar variable objetivo
    df["Churn"] = df["Churn"].map({
        "No": 0,
        "Yes": 1
    })

    return df


# ==================================================
# CONSTRUCCIÓN DEL PIPELINE
# ==================================================

def build_pipeline(X):

    numerical_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numerical_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features)
    ])

    model_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ))
    ])

    return model_pipeline


# ==================================================
# EVALUACIÓN
# ==================================================

def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions),
        "recall": recall_score(y_test, predictions),
        "f1": f1_score(y_test, predictions),
        "roc_auc": roc_auc_score(y_test, probabilities)
    }

    report = classification_report(
        y_test,
        predictions,
        target_names=["No Churn", "Churn"]
    )

    cm = confusion_matrix(y_test, predictions)

    print("\n========== MÉTRICAS ==========")

    for name, value in metrics.items():
        print(f"{name:12}: {value:.4f}")

    print("\n========== CLASSIFICATION REPORT ==========")
    print(report)

    print("\n========== CONFUSION MATRIX ==========")
    print(cm)

    return metrics, report, cm


# ==================================================
# ENTRENAMIENTO Y TRACKING MLFLOW
# ==================================================

def main():

    # Configurar MLflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    # Cargar datos
    df = load_data()

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("========== PARTICIÓN DE DATOS ==========")
    print(f"Train: {X_train.shape}")
    print(f"Test:  {X_test.shape}")

    model = build_pipeline(X_train)

    # Iniciar ejecución MLflow
    with mlflow.start_run(
        run_name="logistic-regression-baseline"
    ):

        # ------------------------------------------
        # REGISTRO DE PARÁMETROS
        # ------------------------------------------

        mlflow.log_params({
            "algorithm": "LogisticRegression",
            "max_iter": 1000,
            "class_weight": "balanced",
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "stratify": True,
            "scaler": "StandardScaler",
            "categorical_encoder": "OneHotEncoder",
            "numerical_imputer": "median",
            "categorical_imputer": "most_frequent",
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "n_features": X_train.shape[1],
            "dataset": "IBM Telco Customer Churn",
            "sklearn_version": sklearn.__version__
        })

        mlflow.set_tags({
            "project": "customer-churn",
            "model_type": "baseline",
            "framework": "scikit-learn"
        })

        # ------------------------------------------
        # ENTRENAMIENTO
        # ------------------------------------------

        print("\nEntrenando modelo...")

        model.fit(X_train, y_train)

        # ------------------------------------------
        # EVALUACIÓN
        # ------------------------------------------

        metrics, report, cm = evaluate_model(
            model,
            X_test,
            y_test
        )

        # Registrar métricas
        mlflow.log_metrics(metrics)

        # ------------------------------------------
        # GUARDAR MODELO LOCAL
        # ------------------------------------------

        MODEL_PATH.mkdir(parents=True, exist_ok=True)

        model_file = MODEL_PATH / "logistic_regression.joblib"

        joblib.dump(model, model_file)

        print("\n========== MODELO GUARDADO ==========")
        print(model_file)

        # ------------------------------------------
        # REGISTRAR ARTEFACTOS
        # ------------------------------------------

        with tempfile.TemporaryDirectory() as tmp_dir:

            tmp_path = Path(tmp_dir)

            # Informe de clasificación
            report_file = tmp_path / "classification_report.txt"
            report_file.write_text(report)

            # Matriz de confusión
            cm_file = tmp_path / "confusion_matrix.csv"

            pd.DataFrame(
                cm,
                index=["Actual_No_Churn", "Actual_Churn"],
                columns=["Predicted_No_Churn", "Predicted_Churn"]
            ).to_csv(cm_file)

            mlflow.log_artifact(
                str(report_file),
                artifact_path="evaluation"
            )

            mlflow.log_artifact(
                str(cm_file),
                artifact_path="evaluation"
            )

        # ------------------------------------------
        # REGISTRAR PIPELINE COMPLETO EN MLFLOW
        # ------------------------------------------

        """
        mlflow.sklearn.log_model(
            sk_model=model,
            name="customer-churn-pipeline",
            skops_trusted_types={"numpy.dtype"}
        )
        """
        mlflow.sklearn.log_model(
            sk_model=model,
            name="customer-churn-pipeline",
            serialization_format="pickle"
        )

        print("\n========== MLFLOW ==========")
        print("Experimento:", MLFLOW_EXPERIMENT_NAME)
        print("Run ID:", mlflow.active_run().info.run_id)

        print("\nEntrenamiento y registro MLflow finalizados correctamente.")


if __name__ == "__main__":
    main()
