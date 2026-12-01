# Smart Study

Calm, editorial student stress prediction and explainable wellness telemetry web application with a FastAPI + `scikit-learn` backend.

## Structure

- `backend/app.py` — FastAPI server providing `/api/health`, `/api/model-info`, `/api/predict`, and `/api/whatif` endpoints and serving the frontend.
- `ml/train_model.py` — Reproducible Python training and evaluation script (`LogisticRegression`, `RandomForestClassifier`, `HistGradientBoostingClassifier`).
- `ml/stress_model.joblib` & `ml/model_artifacts.json` — Trained `scikit-learn` pipeline and cross-validated benchmark metadata.
- `index.html`, `styles.css`, `js/app.js`, `js/inference.js` — Light/Dark theme editorial frontend with live FastAPI inference and automatic offline browser fallback.
- `tests/test_backend.py` — Backend API and inference parity test suite.

## Running Locally

Start the FastAPI backend:

```bash
uvicorn backend.app:app --host 127.0.0.1 --port 8080
```

Then open `http://localhost:8080` (API docs available at `http://localhost:8080/docs`).
