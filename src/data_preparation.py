from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

RAW_PATH = Path("data/raw/spam.csv")
OUT_DIR = Path("data/features")

def main():
    print("INICIO data_preparation.py")
    print("Buscando archivo:", RAW_PATH.resolve())

    if not RAW_PATH.exists():
        raise FileNotFoundError(f"No existe {RAW_PATH}. Coloca spam.csv en data/raw/")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(RAW_PATH, encoding="cp1252")
    print("Columnas:", list(df.columns))
    print("Filas:", len(df))

    df = df[["v1", "v2"]].dropna()
    df = df.rename(columns={"v1": "label", "v2": "text"})

    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["label"]
    )

    train_df.to_csv(OUT_DIR / "train.csv", index=False)
    test_df.to_csv(OUT_DIR / "test.csv", index=False)

    print("OK:")
    print("- data/features/train.csv")
    print("- data/features/test.csv")

if __name__ == "__main__":
    main()