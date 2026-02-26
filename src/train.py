from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

TRAIN_PATH = Path("data/training/iris_training.csv")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "model.pkl"


def main():
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(
            f"No existe {TRAIN_PATH}. Ejecuta primero: python src\\data_preparation.py"
        )

    df = pd.read_csv(TRAIN_PATH)

    # X = variables de entrada, y = etiqueta a predecir
    X = df.drop(columns=["label"])
    y = df["label"]

    # separar datos: entrenamiento (80%) y prueba (20%)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # pipeline = estandarizar + modelo
    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500)),
        ]
    )

    model.fit(X_train, y_train)

    # evaluar
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    # guardar modelo
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print(f"[OK] Modelo guardado en: {MODEL_PATH}")
    print(f"[METRIC] Accuracy: {acc:.4f}")
    print("[METRIC] Confusion Matrix:")
    print(cm)
    print("[METRIC] Classification Report:")
    print(report)


if __name__ == "__main__":
    main()