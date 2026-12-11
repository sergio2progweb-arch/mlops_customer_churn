import mlflow
import os
import pandas as pd

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ============================================================
# CONFIGURACIÓN
# ============================================================

"""
MLFLOW_TRACKING_URI = "http://localhost:5000"
MODEL_URI = (
    "models:/m-09a25ac56a71476381de75fdba58e9fb"
)
"""

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://localhost:5000"
)

MODEL_URI = os.getenv(
    "MODEL_URI",
    "models:/m-09a25ac56a71476381de75fdba58e9fb"
)

model = None


# ============================================================
# ESQUEMA DE ENTRADA
# ============================================================

class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(ge=0, le=72)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


# ============================================================
# CARGA DEL MODELO
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model

    print("Conectando con MLflow...")

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    #model = mlflow.pyfunc.load_model(MODEL_URI)
    model = mlflow.sklearn.load_model(MODEL_URI)

    print("Modelo cargado correctamente.")

    yield

    print("API finalizada.")


# ============================================================
# APLICACIÓN FASTAPI
# ============================================================

app = FastAPI(
    title="Customer Churn Prediction API",
    description=(
        "API para estimar el riesgo de abandono "
        "de clientes de telecomunicaciones."
    ),
    version="1.0.0",
    lifespan=lifespan
)


# ============================================================
# ENDPOINTS
# ============================================================

@app.get("/")
def root():
    return {
        "message": "Customer Churn Prediction API",
        "status": "online"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy" if model is not None else "unavailable",
        "model_loaded": model is not None
    }


@app.post("/predict")
def predict(customer: CustomerData):

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Modelo no disponible"
        )

    try:
        # Convertimos los datos recibidos en DataFrame
        data = pd.DataFrame([customer.model_dump()])

        # Predicción
        prediction = int(model.predict(data)[0])

        # Probabilidades de cada clase
        probabilities = model.predict_proba(data)[0]

        churn_probability = float(probabilities[1])

        return {
            "prediction": prediction,
            "churn": bool(prediction),
            "churn_label": (
                "Churn" if prediction == 1 else "No Churn"
            ),
            "churn_probability": round(churn_probability, 4)
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error durante la predicción: {str(e)}"
        )
