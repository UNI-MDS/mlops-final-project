import pandas as pd
from sklearn.preprocessing import StandardScaler

RAW_PATH = "data/raw/steel_plates_faults.csv"
X_OUT = "data/training/X_train.csv"
Y_OUT = "data/training/y_train.csv"

TARGET_COLS = [
    'Pastry', 'Z_Scratch', 'K_Scatch',
    'Stains', 'Dirtiness', 'Bumps', 'Other_Faults'
]

FEATURE_ORDER = [
    "X_Minimum", "X_Maximum", "Y_Minimum", "Y_Maximum",
    "Pixels_Areas", "X_Perimeter", "Y_Perimeter",
    "Sum_of_Luminosity", "Minimum_of_Luminosity", "Maximum_of_Luminosity",
    "Length_of_Conveyer", "TypeOfSteel_A300", "TypeOfSteel_A400",
    "Steel_Plate_Thickness", "Edges_Index", "Empty_Index", "Square_Index",
    "Outside_X_Index", "Edges_X_Index", "Edges_Y_Index",
    "Outside_Global_Index", "LogOfAreas", "Log_X_Index", "Log_Y_Index",
    "Orientation_Index", "Luminosity_Index", "SigmoidOfAreas"
]

def prepare_data():
    df = pd.read_csv(RAW_PATH)

    # Crear columna target
    df["fault_type"] = df[TARGET_COLS].idxmax(axis=1)

    # Seleccionar features y escalar
    X = df[FEATURE_ORDER]
    y = df["fault_type"]

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=FEATURE_ORDER)

    X_scaled.to_csv(X_OUT, index=False)
    y.to_csv(Y_OUT, index=False)

    print("✅ Datos preparados y escalados correctamente")

if __name__ == "__main__":
    prepare_data()