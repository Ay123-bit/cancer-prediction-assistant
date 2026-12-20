"""Naye patient ka cancer risk nikalna.

Chalane ke liye (project root se):
    python -m src.predict                 # test set ke 5 patients ka demo
    python -m src.predict --csv file.csv  # apni CSV (same 30 feature columns)
"""
import argparse
import joblib
import pandas as pd

from src.config import MODELS_DIR, DATA_PROCESSED, TARGET_COL


def risk_level(p: float) -> str:
    return "HIGH" if p >= 0.7 else "MODERATE" if p >= 0.4 else "LOW"


def predict_patients(X: pd.DataFrame) -> pd.DataFrame:
    model = joblib.load(MODELS_DIR / "best_model.pkl")
    p = model.predict_proba(X)[:, 1]
    return pd.DataFrame({
        "P(cancer) %": (p * 100).round(1),
        "Prediction": ["Cancer" if v >= 0.5 else "Healthy" for v in p],
        "Risk": [risk_level(v) for v in p],
    }, index=X.index)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="Patients ki CSV (feature columns)")
    args = ap.parse_args()

    if args.csv:
        data = pd.read_csv(args.csv).drop(columns=[TARGET_COL], errors="ignore")
        print(predict_patients(data))
    else:
        test = pd.read_csv(DATA_PROCESSED / "test.csv")
        out = predict_patients(test.drop(columns=TARGET_COL).head(5))
        out["Actual"] = test[TARGET_COL].head(5).map({1: "Cancer", 0: "Healthy"})
        print(out)
    print("\nDisclaimer: educational project only, not a medical diagnosis tool.")
