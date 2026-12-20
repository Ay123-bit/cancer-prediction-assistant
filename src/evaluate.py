"""Metrics: Accuracy, Precision, Recall, F1, ROC-AUC."""
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

from src.config import METRICS_DIR


def compute_metrics(model, X, y) -> dict:
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    return {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred),
        "F1 Score": f1_score(y, pred),
        "ROC-AUC": roc_auc_score(y, proba),
    }


def evaluate_models(models: dict, X, y) -> pd.DataFrame:
    return pd.DataFrame({n: compute_metrics(m, X, y) for n, m in models.items()}).T.round(4)


def save_comparison(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    """Before vs After tuning ek table me."""
    before_ = before.add_suffix(" (before)")
    after_ = after.add_suffix(" (after)")
    table = pd.concat([before_, after_], axis=1)
    table["F1 gain"] = (after["F1 Score"] - before["F1 Score"]).round(4)
    before.to_csv(METRICS_DIR / "metrics_baseline.csv")
    after.to_csv(METRICS_DIR / "metrics_tuned.csv")
    table.to_csv(METRICS_DIR / "comparison_before_after.csv")
    return table
