from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_PATH = Path("models/model.pkl")

app = FastAPI(title="MLOps Final Project - Iris", version="1.0.0")

# aquí guardaremos el modelo ya cargado
model = None


class PredictRequest(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


@app.on_event("startup")
def load_model():
    global model
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No existe {MODEL_PATH}. Ejecuta primero: python src\\train.py"
        )
    model = joblib.load(MODEL_PATH)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(req: PredictRequest):
    # OJO: nombres EXACTOS como aparecen en el CSV de Iris
    X = pd.DataFrame(
        [[req.sepal_length, req.sepal_width, req.petal_length, req.petal_width]],
        columns=[
            "sepal length (cm)",
            "sepal width (cm)",
            "petal length (cm)",
            "petal width (cm)",
        ],
    )

    pred = int(model.predict(X)[0])
    return {"prediction": pred}