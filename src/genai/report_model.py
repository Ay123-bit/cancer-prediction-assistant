"""Extract Wisconsin breast-cancer features from a report image and score models.

This only predicts when every one of the model's 30 numeric input features is
explicitly present in the uploaded image. It does not infer missing values.
"""
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import ollama

from src.config import MODELS_DIR, DATA_PROCESSED, TARGET_COL, METRICS_DIR

VISION_MODEL = "gemma3:4b"
MODEL_FILES = {
    "Logistic Regression": "tuned_logistic_regression.pkl",
    "PCA + Logistic": "tuned_pca_logistic.pkl",
    "Linear Regression": "tuned_linear_regression.pkl",
    "Sigmoid (scratch)": "tuned_sigmoid_scratch.pkl",
    "Random Forest": "adv_random_forest.pkl",
    "Gradient Boosting": "adv_gradient_boosting.pkl",
    "SVM (RBF)": "adv_svm_rbf.pkl",
    "KNN": "adv_knn.pkl",
    "Neural Net (MLP)": "adv_neural_net_mlp.pkl",
    "Voting Ensemble": "adv_voting_ensemble.pkl",
    "Stacking Ensemble": "adv_stacking_ensemble.pkl",
}


def _feature_names():
    train = pd.read_csv(DATA_PROCESSED / "train.csv")
    return [c for c in train.columns if c != TARGET_COL]


def _extract_json(image_bytes, features):
    prompt = (
        "Read the uploaded clinical report image and extract numeric measurements "
        "for the Wisconsin Diagnostic Breast Cancer dataset. Return ONLY valid JSON "
        "with exactly these keys, using null for any value not explicitly visible: "
        + json.dumps(features, ensure_ascii=False)
        + ". Do not diagnose, estimate, convert units, or fill in missing values. "
        "Values may be decimals."
    )
    response = ollama.chat(
        model=VISION_MODEL,
        format="json",
        messages=[
            {"role": "system", "content": "Extract text faithfully. Never guess values."},
            {"role": "user", "content": prompt, "images": [image_bytes]},
        ],
    )
    raw = response.message.content or "{}"
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, flags=re.S)
        if not match:
            raise ValueError("Image se readable JSON measurements nahi mile.")
        return json.loads(match.group(0))


def _probability(model, row):
    if hasattr(model, "predict_proba"):
        probs = np.asarray(model.predict_proba(row))
        classes = list(getattr(model, "classes_", [0, 1]))
        idx = classes.index(1) if 1 in classes else probs.shape[1] - 1
        return float(probs[0, idx])
    if hasattr(model, "decision_function"):
        score = float(np.asarray(model.decision_function(row)).ravel()[0])
        return float(1 / (1 + np.exp(-np.clip(score, -30, 30))))
    return float(np.clip(np.asarray(model.predict(row)).ravel()[0], 0, 1))


def predict_from_report_image(image_bytes):
    features = _feature_names()
    extracted = _extract_json(image_bytes, features)
    missing = [name for name in features if extracted.get(name) is None]
    if missing:
        return {
            "status": "incomplete",
            "missing": missing,
            "extracted": {k: extracted.get(k) for k in features if extracted.get(k) is not None},
        }

    values = {}
    invalid = []
    for name in features:
        try:
            values[name] = float(extracted[name])
            if not np.isfinite(values[name]):
                invalid.append(name)
        except (TypeError, ValueError):
            invalid.append(name)
    if invalid:
        return {"status": "invalid", "invalid": invalid}

    row = pd.DataFrame([values], columns=features)
    results = []
    leaderboard_path = METRICS_DIR / "advanced_leaderboard.csv"
    if leaderboard_path.exists():
        leaderboard = pd.read_csv(leaderboard_path, index_col=0)
    else:
        leaderboard = pd.DataFrame()
    for name, filename in MODEL_FILES.items():
        path = MODELS_DIR / filename
        if not path.exists():
            continue
        try:
            model = joblib.load(path)
            p = _probability(model, row)
            threshold = 0.5
            if name == "Logistic Regression":
                summary = METRICS_DIR / "advanced_summary.json"
                if summary.exists():
                    info = json.loads(summary.read_text(encoding="utf-8"))
                    if info.get("best_model") == name:
                        threshold = float(info.get("chosen_threshold", 0.5))
            row_result = {
                "Model": name,
                "Cancer probability": p,
                "Prediction": "Cancer-like" if p >= threshold else "Healthy-like",
                "Threshold": threshold,
            }
            if name in leaderboard.index:
                for metric in ("CV Acc", "CV F1", "Test Acc", "Test F1", "Test Recall", "Test AUC"):
                    if metric in leaderboard.columns:
                        row_result[metric] = float(leaderboard.loc[name, metric])
            results.append(row_result)
        except Exception as exc:
            results.append({"Model": name, "Error": str(exc)})

    return {"status": "ok", "features": values, "results": results}
