from flask import Flask, request, jsonify
import numpy as np
import pandas as pd
import joblib
import os
from datetime import datetime

app = Flask(__name__)
model = joblib.load("models/fault_model.pkl")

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

TEST_CASES_DIR = "tests"
os.makedirs(TEST_CASES_DIR, exist_ok=True)

@app.route("/predict", methods=["POST"])
def predict():
	data = request.get_json()
	if not data:
		return jsonify({"error": "No JSON received"}), 400

	missing = [f for f in FEATURE_ORDER if f not in data]
	if missing:
		return jsonify({"error": f"Missing features: {missing}"}), 400

	X = np.array([data[f] for f in FEATURE_ORDER]).reshape(1, -1)
	prediction = model.predict(X)[0]

	# Guardar caso de prueba
	timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")  # _f = microsegundos
	case_path = os.path.join(TEST_CASES_DIR, f"{timestamp}.csv")
	pd.DataFrame([data], columns=FEATURE_ORDER).assign(prediction=prediction).to_csv(case_path, index=False)

	return jsonify({"prediction": prediction, "test_case_saved": case_path})

if __name__ == "__main__":
    print("\nRUTAS REGISTRADAS EN FLASK:")
    for rule in app.url_map.iter_rules():
        print(f"{rule.endpoint}: {rule} -> Métodos: {rule.methods}")
    print()
    app.run(debug=True, port=5002)