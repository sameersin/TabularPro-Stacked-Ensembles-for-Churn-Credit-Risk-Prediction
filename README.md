# TabularPro: Stacking & Meta‑Learning for Churn/Credit Risk

High‑performance tabular ML with **LightGBM/XGBoost/CatBoost** base models +
`StackingClassifier` meta‑learner, **Optuna** tuning, **SHAP** explainability,
and a **FastAPI** prediction endpoint. Docker‑ready.

## Why this is hire‑signal
- Shows pragmatic tabular excellence with solid MLOps hooks.
- Clear EDA → feature engineering → tuning → calibration → model card.
- Balanced accuracy/AUC with interpretability (SHAP).

## Quickstart
1) Download a dataset (choose one):
   - IBM **Telco Customer Churn** (CSV) — place in `data/telecom_churn.csv`.
   - **LendingClub** loans — place in `data/loans.csv`.
   - **Home Credit** — follow competition layout (not included).

2) Setup & train:
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python app/train.py --data data/telecom_churn.csv --target Churn
# produces: artifacts/model.pkl, artifacts/columns.json, reports/metrics.json
```

3) Serve:
```bash
uvicorn app.predict:app --reload
# POST /predict with a JSON row -> probability of churn/default
```

## Files
```
TabularPro/
  app/
    train.py
    predict.py
    utils.py
  data/
    sample_small.csv   # tiny demo data
  artifacts/           # saved models
  reports/             # metrics, SHAP summary, model card placeholder
  tests/
    test_train.py
  requirements.txt
  Dockerfile
  README.md
```

## Resume Bullets
- Built **stacked ensemble** (LightGBM/XGBoost/CatBoost) with Optuna tuning and SHAP explanations; delivered FastAPI scoring service and Docker image.
- Designed reproducible training with fixed splits, calibration, model persistence, and **model card** JSON; achieved strong AUC/PR on Telco/LendingClub datasets.
