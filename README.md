# MLOps Introduction: Final Project
FInal work description in  the [final_project_description.md](final_project_description.md) file.

Student info:
- Full name: Manuel Rengifo
- e-mail: manuel.rengifo.c@uni.pe
- Grupo: G2


## Project Name: Iris Flower Classification API using MLOps Workflow

### Project Description

This project implements a complete Machine Learning Operations (MLOps) workflow using the Iris dataset available in scikit-learn.

The workflow includes:

- Data preparation and dataset generation.
- Model training using Logistic Regression.
- Model serialization using joblib.
- Deployment of a REST API using FastAPI.
- Prediction serving through HTTP requests.

The goal is to demonstrate reproducibility and deployment of a Machine Learning model following MLOps principles.

---

### How to Run the Project

Create virtual environment:

```bash
python -m venv .venv
```

Activate environment:

```bash
.\.venv\Scripts\activate.bat
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Generate dataset:

```bash
python src\data_preparation.py
```

Train model:

```bash
python src\train.py
```

Run API:

```bash
uvicorn src.serving:app --reload
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Prediction example:

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"sepal_length\":5.1,\"sepal_width\":3.5,\"petal_length\":1.4,\"petal_width\":0.2}"
```

---

### Results

See detailed results in:

```
reports/results.md
```


