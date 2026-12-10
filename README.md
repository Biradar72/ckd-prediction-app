# Chronic Kidney Disease (CKD) Prediction App

An educational machine learning and rule-based web application for exploring Chronic Kidney Disease risk patterns across 21 physiological and clinical parameters.

> **Disclaimer:** This is an educational ML prototype only — it is **not** a clinically validated diagnostic system and should not be used for medical diagnosis or treatment decisions.

---

## Overview

The application compares two prediction approaches side-by-side:
1. **Machine Learning (XGBoost):** A trained XGBoost classification pipeline (`xgboost_ckd_model.pkl`) predicting CKD probability, risk level (`Low`, `Moderate`, `High`), and confidence across 21 input features (`age`, `bp`, `sg`, `al`, `su`, `rbc`, `pc`, `pcc`, `ba`, `bu`, `sc`, `sod`, `pot`, `hemo`, `wc`, `htn`, `dm`, `cad`, `appet`, `pe`, `ane`).
2. **Rule-Based Logic (`rule_based.py`):** Deterministic threshold rules based on standard physiological indicators (blood pressure, specific gravity, albumin, serum creatinine, blood urea, hemoglobin, pus cells, red blood cells, white blood cells, appetite, hypertension).

---

## Architecture & Endpoints

- **FastAPI Web App (`main.py`):**
  - `GET /` — Interactive web interface (`templates/index.html`) with 1-click Healthy/At-Risk sample loaders and batch CSV evaluation
  - `POST /api/predict` — Single-patient XGBoost prediction + biomarker insights
  - `POST /api/rule-based` — Deterministic rule-based evaluation
  - `POST /api/predict/batch` — Batch CSV prediction endpoint
  - `GET /api/sample/{sample_type}` — Sample `healthy` and `at_risk` records
  - `GET /health` — Service health & model status
  - `GET /docs` & `GET /redoc` — Interactive OpenAPI documentation
- **Alternative Entrypoints:** `flask_app.py` (Flask) and `app.py` (legacy Streamlit UI).

---

## Local Run

```bash
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

Then open `http://127.0.0.1:8000` (or `/docs` for Swagger UI).
