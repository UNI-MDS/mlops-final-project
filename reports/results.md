## Results

### Training

- Dataset: Iris (scikit-learn built-in)
- Model: StandardScaler + LogisticRegression
- Accuracy: ~0.93

### Serving tests

#### Health check

```bash
curl http://127.0.0.1:8000/health
```

Response:

```json
{"status":"ok"}
```

---

#### Prediction test

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"sepal_length\":5.1,\"sepal_width\":3.5,\"petal_length\":1.4,\"petal_width\":0.2}"
```

Response:

```json
{"prediction":0}
```