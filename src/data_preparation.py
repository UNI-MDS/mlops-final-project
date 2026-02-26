from pathlib import Path
import pandas as pd
from sklearn.datasets import load_iris

RAW_DIR = Path("data/raw")
TRAIN_DIR = Path("data/training")

def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)

    iris = load_iris(as_frame=True)
    df = iris.frame.copy()           # features + target
    df = df.rename(columns={"target": "label"})

    raw_path = RAW_DIR / "iris_raw.csv"
    train_path = TRAIN_DIR / "iris_training.csv"

    df.to_csv(raw_path, index=False)
    df.to_csv(train_path, index=False)

    print("[OK] Dataset generado")
    print(f"[OK] Raw: {raw_path}")
    print(f"[OK] Training: {train_path}")
    print(df.head())

if __name__ == "__main__":
    main()