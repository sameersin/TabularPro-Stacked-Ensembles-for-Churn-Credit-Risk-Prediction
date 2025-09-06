import pandas as pd
import numpy as np

def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df

def basic_preprocess(df: pd.DataFrame) -> pd.DataFrame:
    # simple demo: strip spaces in column names, convert target to 0/1 if 'Churn' style
    df = df.copy()
    df.columns = [c.strip().replace(" ", "_") for c in df.columns]
    if "Churn" in df.columns:
        df["Churn"] = df["Churn"].astype(str).str.strip().map({"Yes":1, "No":0}).fillna(df["Churn"]).astype(int)
    return df
