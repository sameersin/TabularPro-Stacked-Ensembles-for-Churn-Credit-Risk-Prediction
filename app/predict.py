from fastapi import FastAPI
from pydantic import BaseModel
import joblib, json

app = FastAPI(title="TabularPro Predictor", version="1.0.0")
_model = joblib.load("artifacts/model.pkl")

class Row(BaseModel):
    __root__: dict

@app.post("/predict")
def predict(row: Row):
    X = [row.__root__]
    proba = float(_model.predict_proba(X)[0][1])
    return {"probability": proba}
