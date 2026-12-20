"""Baseline (default parameters) training."""
import logging
import joblib

from src.config import MODELS_DIR
from src.models import build_models

log = logging.getLogger(__name__)


def slug(name: str) -> str:
    return (name.lower().replace(" + ", "_").replace(" ", "_")
            .replace("(", "").replace(")", ""))


def train_baselines(X_train, y_train) -> dict:
    models = build_models()
    for name, model in models.items():
        model.fit(X_train, y_train)
        joblib.dump(model, MODELS_DIR / f"baseline_{slug(name)}.pkl")
        log.info("Trained baseline: %s", name)
    return models
