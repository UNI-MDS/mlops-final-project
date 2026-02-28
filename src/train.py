from pathlib import Path
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, f1_score

FEAT_DIR = Path("data/features")
MODEL_DIR = Path("models")
REPORTS_DIR = Path("reports")

def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(FEAT_DIR / "train.csv")
    test_df = pd.read_csv(FEAT_DIR / "test.csv")

    X_train = train_df["text"].astype(str)
    y_train = train_df["label"].astype(str)
    X_test = test_df["text"].astype(str)
    y_test = test_df["label"].astype(str)

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english")),
        ("clf", LogisticRegression(max_iter=2000))
    ])

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, pos_label="spam")
    report = classification_report(y_test, preds)

    (REPORTS_DIR / "metrics.txt").write_text(
        f"Model: TF-IDF + LogisticRegression\nAccuracy: {acc:.4f}\nF1(spam): {f1:.4f}\n\n{report}",
        encoding="utf-8"
    )

    joblib.dump(pipeline, MODEL_DIR / "spam_classifier.joblib")

    print("OK:")
    print("- models/spam_classifier.joblib")
    print("- reports/metrics.txt")

if __name__ == "__main__":
    main()