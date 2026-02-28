from pathlib import Path
import joblib
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_PATH = Path("models/spam_classifier.joblib")

app = FastAPI(title="SMS Spam Classifier API", version="1.0")
model = None

class PredictRequest(BaseModel):
    text: str

@app.on_event("startup")
def load_model():
    global model
    if not MODEL_PATH.exists():
        raise RuntimeError("Model not found. Run: python src/train.py")
    model = joblib.load(MODEL_PATH)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(req: PredictRequest):
    pred = model.predict([req.text])[0]

    prob_spam = None
    if hasattr(model, "predict_proba"):
        classes = list(model.classes_)
        if "spam" in classes:
            spam_idx = classes.index("spam")
            prob_spam = float(model.predict_proba([req.text])[0][spam_idx])

    return {"prediction": str(pred), "prob_spam": prob_spam}
