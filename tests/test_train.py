import os, json, shutil, pandas as pd
from app.utils import basic_preprocess
from app.train import main as train_main

def test_train_smoke(tmp_path, monkeypatch):
    # create tiny CSV
    csv = tmp_path / "tiny.csv"
    csv.write_text("A,B,Churn\n1,cat,Yes\n2,dog,No\n3,cat,Yes\n", encoding="utf-8")
    # run training
    import sys
    sys.argv = ["train.py", "--data", str(csv), "--target", "Churn"]
    train_main()
    assert os.path.exists("artifacts/model.pkl")
    assert os.path.exists("reports/metrics.json")
