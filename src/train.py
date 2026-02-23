import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib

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

# Cargar datos
X = pd.read_csv("data/training/X_train.csv")[FEATURE_ORDER]
y = pd.read_csv("data/training/y_train.csv").values.ravel()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# RandomForest con GridSearch opcional
param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2],
}

rf = RandomForestClassifier(random_state=42, n_jobs=-1)

grid = GridSearchCV(rf, param_grid, cv=3, n_jobs=-1, scoring="f1_macro")
grid.fit(X_train, y_train)

best_model = grid.best_estimator_
print("✅ Mejor modelo encontrado con GridSearch:", grid.best_params_)

# Evaluación
y_pred = best_model.predict(X_test)
print(classification_report(y_test, y_pred))

# Guardar modelo
joblib.dump(best_model, "models/fault_model.pkl")
print("✅ Modelo guardado en models/fault_model.pkl")