"""Fine tuning: GridSearchCV har model ke hyperparameters par."""
import json
import logging
import joblib
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.config import (MODELS_DIR, METRICS_DIR, RANDOM_STATE,
                        CV_FOLDS, TUNING_SCORE)
from src.models import build_models
from src.train import slug

log = logging.getLogger(__name__)

PARAM_GRIDS = {
    "Linear Regression": {
        "clf__threshold": [0.3, 0.4, 0.5, 0.6],
    },
    "Logistic Regression": {
        "clf__C": [0.01, 0.1, 1, 10, 100],
        "clf__penalty": ["l1", "l2"],
        "clf__solver": ["liblinear"],
    },
    "PCA + Logistic": {
        "pca__n_components": [2, 5, 8, 10, 15, 20],
        "clf__C": [0.01, 0.1, 1, 10, 100],
    },
    "Sigmoid (scratch)": {
        "clf__lr": [0.01, 0.05, 0.1, 0.5],
        "clf__epochs": [500, 1000, 2000],
        "clf__l2": [0.0, 0.01, 0.1, 1.0],
    },
}


def tune_models(X_train, y_train) -> dict:
    """Return: {name: {"model": best_pipeline, "params": dict, "cv_score": float}}"""
    cv = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    tuned, summary = {}, {}
    for name, pipe in build_models().items():
        log.info("Tuning %s ...", name)
        gs = GridSearchCV(pipe, PARAM_GRIDS[name], scoring=TUNING_SCORE,
                          cv=cv, n_jobs=-1, refit=True)
        gs.fit(X_train, y_train)
        tuned[name] = {"model": gs.best_estimator_,
                       "params": gs.best_params_,
                       "cv_score": gs.best_score_}
        summary[name] = {"best_params": gs.best_params_,
                         f"cv_{TUNING_SCORE}": round(float(gs.best_score_), 4)}
        joblib.dump(gs.best_estimator_, MODELS_DIR / f"tuned_{slug(name)}.pkl")
        log.info("  best params: %s | CV %s = %.4f",
                 gs.best_params_, TUNING_SCORE, gs.best_score_)
    with open(METRICS_DIR / "best_params.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    return tuned
