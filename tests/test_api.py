import requests

url = "http://127.0.0.1:5002/predict"

# Lista de 5 casos de prueba
test_cases = [
    {
        "X_Minimum": 0, "X_Maximum": 255, "Y_Minimum": 0, "Y_Maximum": 255,
        "Pixels_Areas": 1000, "X_Perimeter": 120, "Y_Perimeter": 110,
        "Sum_of_Luminosity": 5000, "Minimum_of_Luminosity": 10, "Maximum_of_Luminosity": 200,
        "Length_of_Conveyer": 1000, "TypeOfSteel_A300": 1, "TypeOfSteel_A400": 0,
        "Steel_Plate_Thickness": 2, "Edges_Index": 0.5, "Empty_Index": 0.1, "Square_Index": 0.9,
        "Outside_X_Index": 0.2, "Edges_X_Index": 0.3, "Edges_Y_Index": 0.4,
        "Outside_Global_Index": 0.6, "LogOfAreas": 6.9, "Log_X_Index": 1.2, "Log_Y_Index": 1.1,
        "Orientation_Index": 0.5, "Luminosity_Index": 0.8, "SigmoidOfAreas": 0.7
    },
    {
        "X_Minimum": 5, "X_Maximum": 200, "Y_Minimum": 10, "Y_Maximum": 220,
        "Pixels_Areas": 1200, "X_Perimeter": 130, "Y_Perimeter": 115,
        "Sum_of_Luminosity": 4500, "Minimum_of_Luminosity": 5, "Maximum_of_Luminosity": 180,
        "Length_of_Conveyer": 1050, "TypeOfSteel_A300": 0, "TypeOfSteel_A400": 1,
        "Steel_Plate_Thickness": 3, "Edges_Index": 0.6, "Empty_Index": 0.05, "Square_Index": 0.85,
        "Outside_X_Index": 0.25, "Edges_X_Index": 0.35, "Edges_Y_Index": 0.45,
        "Outside_Global_Index": 0.65, "LogOfAreas": 7.0, "Log_X_Index": 1.3, "Log_Y_Index": 1.15,
        "Orientation_Index": 0.55, "Luminosity_Index": 0.75, "SigmoidOfAreas": 0.65
    },
    {
        "X_Minimum": 2, "X_Maximum": 240, "Y_Minimum": 5, "Y_Maximum": 230,
        "Pixels_Areas": 900, "X_Perimeter": 125, "Y_Perimeter": 112,
        "Sum_of_Luminosity": 4800, "Minimum_of_Luminosity": 8, "Maximum_of_Luminosity": 190,
        "Length_of_Conveyer": 1020, "TypeOfSteel_A300": 1, "TypeOfSteel_A400": 0,
        "Steel_Plate_Thickness": 2.5, "Edges_Index": 0.55, "Empty_Index": 0.12, "Square_Index": 0.88,
        "Outside_X_Index": 0.22, "Edges_X_Index": 0.32, "Edges_Y_Index": 0.42,
        "Outside_Global_Index": 0.62, "LogOfAreas": 6.8, "Log_X_Index": 1.25, "Log_Y_Index": 1.12,
        "Orientation_Index": 0.52, "Luminosity_Index": 0.78, "SigmoidOfAreas": 0.68
    },
    {
        "X_Minimum": 1, "X_Maximum": 250, "Y_Minimum": 3, "Y_Maximum": 240,
        "Pixels_Areas": 1100, "X_Perimeter": 128, "Y_Perimeter": 118,
        "Sum_of_Luminosity": 4700, "Minimum_of_Luminosity": 6, "Maximum_of_Luminosity": 185,
        "Length_of_Conveyer": 1010, "TypeOfSteel_A300": 0, "TypeOfSteel_A400": 1,
        "Steel_Plate_Thickness": 3.2, "Edges_Index": 0.58, "Empty_Index": 0.08, "Square_Index": 0.87,
        "Outside_X_Index": 0.28, "Edges_X_Index": 0.38, "Edges_Y_Index": 0.48,
        "Outside_Global_Index": 0.68, "LogOfAreas": 7.1, "Log_X_Index": 1.35, "Log_Y_Index": 1.18,
        "Orientation_Index": 0.57, "Luminosity_Index": 0.72, "SigmoidOfAreas": 0.66
    },
    {
        "X_Minimum": 4, "X_Maximum": 245, "Y_Minimum": 7, "Y_Maximum": 235,
        "Pixels_Areas": 950, "X_Perimeter": 122, "Y_Perimeter": 114,
        "Sum_of_Luminosity": 4900, "Minimum_of_Luminosity": 9, "Maximum_of_Luminosity": 195,
        "Length_of_Conveyer": 1030, "TypeOfSteel_A300": 1, "TypeOfSteel_A400": 0,
        "Steel_Plate_Thickness": 2.8, "Edges_Index": 0.53, "Empty_Index": 0.11, "Square_Index": 0.86,
        "Outside_X_Index": 0.24, "Edges_X_Index": 0.34, "Edges_Y_Index": 0.44,
        "Outside_Global_Index": 0.64, "LogOfAreas": 6.95, "Log_X_Index": 1.28, "Log_Y_Index": 1.14,
        "Orientation_Index": 0.54, "Luminosity_Index": 0.79, "SigmoidOfAreas": 0.69
    }
]

# Ejecutar todos los casos
for i, case in enumerate(test_cases, start=1):
    response = requests.post(url, json=case)
    print(f"\nCaso {i}: Status code {response.status_code}")
    try:
        print("Predicción:", response.json())
    except Exception as e:
        print("Error al parsear JSON:", e)