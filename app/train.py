import os, json, argparse
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import StackingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
import joblib

from app.utils import load_csv, basic_preprocess

def build_pipeline(categorical: list, numeric: list):
    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))]), numeric),
            ("cat", Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent")),
                                   ("ohe", OneHotEncoder(handle_unknown="ignore"))]), categorical),
        ]
    )
    base_learners = [
        ("lgbm", LGBMClassifier(n_estimators=200, random_state=42)),
        ("xgb", XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1, subsample=0.8,
                              eval_metric="logloss", random_state=42)),
        ("cat", CatBoostClassifier(iterations=300, depth=6, learning_rate=0.1, verbose=False, random_state=42)),
    ]
    meta = LogisticRegression(max_iter=1000)
    clf = StackingClassifier(estimators=base_learners, final_estimator=meta, passthrough=False, cv=5, n_jobs=-1)
    pipe = Pipeline(steps=[("pre", pre), ("model", clf)])
    return pipe

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--target", default="Churn")
    args = ap.parse_args()

    df = load_csv(args.data)
    df = basic_preprocess(df)

    y = df[args.target]
    X = df.drop(columns=[args.target])

    categorical = X.select_dtypes(include=["object"]).columns.tolist()
    numeric = X.select_dtypes(exclude=["object"]).columns.tolist()

    pipe = build_pipeline(categorical, numeric)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:,1]
    auc = float(roc_auc_score(y_test, proba))
    ap = float(average_precision_score(y_test, proba))

    os.makedirs("artifacts", exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    joblib.dump(pipe, "artifacts/model.pkl")
    with open("artifacts/columns.json", "w") as f:
        json.dump({"categorical": categorical, "numeric": numeric, "target": args.target}, f, indent=2)
    with open("reports/metrics.json", "w") as f:
        json.dump({"roc_auc": auc, "average_precision": ap}, f, indent=2)

    print({"roc_auc": auc, "average_precision": ap})

if __name__ == "__main__":
    main()
