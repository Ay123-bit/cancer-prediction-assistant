from pathlib import Path

files = {}

files["requirements.txt"] = r'''numpy
pandas
matplotlib
scikit-learn
joblib
'''

files["src/__init__.py"] = ""

files["src/config.py"] = r'''"""Saari settings ek jagah: paths, seed, split, cross-validation."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_RAW = BASE_DIR / "data" / "raw"
DATA_PROCESSED = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
PLOTS_DIR = BASE_DIR / "results" / "plots"
METRICS_DIR = BASE_DIR / "results" / "metrics"
LOGS_DIR = BASE_DIR / "results" / "logs"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
TUNING_SCORE = "f1"          # fine tuning isi metric par hogi
TARGET_COL = "cancer"        # 1 = cancer (malignant), 0 = healthy

for _d in (DATA_RAW, DATA_PROCESSED, MODELS_DIR, PLOTS_DIR, METRICS_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
'''

files["src/data_loader.py"] = r'''"""Dataset load karna, train/test split karna aur save karna."""
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from src.config import (DATA_RAW, DATA_PROCESSED, RANDOM_STATE,
                        TEST_SIZE, TARGET_COL)

RAW_CSV = DATA_RAW / "breast_cancer.csv"


def load_dataset() -> pd.DataFrame:
    """Raw CSV na ho to sklearn se banata hai, warna CSV padhta hai."""
    if not RAW_CSV.exists():
        bunch = load_breast_cancer(as_frame=True)
        df = bunch.frame.copy()
        # sklearn me 0 = malignant; hum flip karte hain: 1 = cancer
        df[TARGET_COL] = 1 - df.pop("target")
        df.to_csv(RAW_CSV, index=False)
    return pd.read_csv(RAW_CSV)


def get_split():
    """Stratified train/test split return karta hai (scaling pipeline ke andar hoti hai)."""
    df = load_dataset()
    X = df.drop(columns=TARGET_COL)
    y = df[TARGET_COL]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)

    X_train.assign(**{TARGET_COL: y_train}).to_csv(DATA_PROCESSED / "train.csv", index=False)
    X_test.assign(**{TARGET_COL: y_test}).to_csv(DATA_PROCESSED / "test.csv", index=False)
    return X_train, X_test, y_train, y_test
'''

files["src/preprocessing.py"] = r'''"""Preprocessing helpers: scaling aur PCA."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def make_scaler() -> StandardScaler:
    return StandardScaler()


def make_pca(n_components=0.95, random_state=42) -> PCA:
    """n_components float (0-1) = utna variance rakho, int = itne components."""
    return PCA(n_components=n_components, random_state=random_state)


def explained_variance_curve(X_scaled) -> np.ndarray:
    """Cumulative explained variance (%) har component ke liye."""
    ratios = PCA().fit(X_scaled).explained_variance_ratio_
    return np.cumsum(ratios) * 100
'''

files["src/models.py"] = r'''"""Saare models: Linear, Logistic, PCA+Logistic, aur scratch Sigmoid."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE
from src.preprocessing import make_scaler, make_pca


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


class SigmoidClassifier(BaseEstimator, ClassifierMixin):
    """Logistic model scratch se: sigmoid + gradient descent + L2 penalty."""

    def __init__(self, lr=0.1, epochs=1000, l2=0.01):
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, d = X.shape
        self.classes_ = np.array([0, 1])
        self.w_ = np.zeros(d)
        self.b_ = 0.0
        self.loss_history_ = []
        for _ in range(self.epochs):
            p = sigmoid(X @ self.w_ + self.b_)
            loss = -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))
            loss += self.l2 * np.sum(self.w_ ** 2) / (2 * n)
            self.loss_history_.append(loss)
            dw = (X.T @ (p - y)) / n + self.l2 * self.w_ / n
            db = np.mean(p - y)
            self.w_ -= self.lr * dw
            self.b_ -= self.lr * db
        return self

    def decision_function(self, X):
        return np.asarray(X, dtype=float) @ self.w_ + self.b_

    def predict_proba(self, X):
        p = sigmoid(self.decision_function(X))
        return np.c_[1 - p, p]

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class LinearThresholdClassifier(BaseEstimator, ClassifierMixin):
    """Linear Regression ko classifier banata hai: output ko threshold se 0/1 karta hai."""

    def __init__(self, threshold=0.5):
        self.threshold = threshold

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.reg_ = LinearRegression().fit(X, y)
        return self

    def predict_proba(self, X):
        s = np.clip(self.reg_.predict(X), 0, 1)
        return np.c_[1 - s, s]

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)


def build_models() -> dict:
    """Har model ek Pipeline hai (scaler pehle), isliye raw data seedha de sakte ho."""
    return {
        "Linear Regression": Pipeline([
            ("scaler", make_scaler()),
            ("clf", LinearThresholdClassifier())]),
        "Logistic Regression": Pipeline([
            ("scaler", make_scaler()),
            ("clf", LogisticRegression(max_iter=3000, random_state=RANDOM_STATE))]),
        "PCA + Logistic": Pipeline([
            ("scaler", make_scaler()),
            ("pca", make_pca(0.95, RANDOM_STATE)),
            ("clf", LogisticRegression(max_iter=3000, random_state=RANDOM_STATE))]),
        "Sigmoid (scratch)": Pipeline([
            ("scaler", make_scaler()),
            ("clf", SigmoidClassifier())]),
    }
'''

files["src/train.py"] = r'''"""Baseline (default parameters) training."""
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
'''

files["src/tune.py"] = r'''"""Fine tuning: GridSearchCV har model ke hyperparameters par."""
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
'''

files["src/evaluate.py"] = r'''"""Metrics: Accuracy, Precision, Recall, F1, ROC-AUC."""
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
'''

files["src/visualize.py"] = r'''"""Saare plots results/plots me save hote hain."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve

from src.config import PLOTS_DIR
from src.models import sigmoid
from src.preprocessing import explained_variance_curve


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / name, dpi=130)
    plt.close(fig)


def plot_sigmoid_and_loss(sig_model, X_test, y_test):
    scaler, clf = sig_model.named_steps["scaler"], sig_model.named_steps["clf"]
    z_all = clf.decision_function(scaler.transform(X_test))
    y = np.asarray(y_test)

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    z = np.linspace(-10, 10, 300)
    ax[0].plot(z, sigmoid(z), color="crimson", lw=2)
    ax[0].scatter(z_all[y == 0], sigmoid(z_all[y == 0]), c="green", s=14, alpha=.6, label="Healthy")
    ax[0].scatter(z_all[y == 1], sigmoid(z_all[y == 1]), c="red", s=14, alpha=.6, label="Cancer")
    ax[0].axhline(0.5, ls="--", c="gray")
    ax[0].set(title="Sigmoid curve + test patients", xlabel="z = w.x + b", ylabel="P(cancer)")
    ax[0].legend()
    ax[1].plot(clf.loss_history_, color="navy")
    ax[1].set(title="Sigmoid model: training loss", xlabel="Epoch", ylabel="Cross-entropy")
    _save(fig, "sigmoid_and_loss.png")


def plot_pca(X_train_scaled, X_test_scaled, y_train, y_test):
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].plot(explained_variance_curve(X_train_scaled), marker="o", ms=3)
    ax[0].axhline(95, ls="--", c="red")
    ax[0].set(title="PCA cumulative explained variance", xlabel="Components", ylabel="%")

    pca2 = PCA(n_components=2).fit(X_train_scaled)
    A, B = pca2.transform(X_train_scaled), pca2.transform(X_test_scaled)
    clf = LogisticRegression().fit(A, y_train)
    xx, yy = np.meshgrid(np.linspace(A[:, 0].min() - 1, A[:, 0].max() + 1, 300),
                         np.linspace(A[:, 1].min() - 1, A[:, 1].max() + 1, 300))
    zz = clf.predict_proba(np.c_[xx.ravel(), yy.ravel()])[:, 1].reshape(xx.shape)
    ax[1].contourf(xx, yy, zz, levels=20, cmap="RdYlGn_r", alpha=.6)
    ax[1].scatter(B[:, 0], B[:, 1], c=np.asarray(y_test), cmap="coolwarm", edgecolor="k", s=25)
    ax[1].set(title="PCA 2D decision boundary (red = cancer)", xlabel="PC1", ylabel="PC2")
    _save(fig, "pca_analysis.png")


def plot_confusion_matrices(models: dict, X_test, y_test):
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for ax, (name, m) in zip(axes.ravel(), models.items()):
        ConfusionMatrixDisplay.from_predictions(
            y_test, m.predict(X_test), display_labels=["Healthy", "Cancer"],
            ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(name)
    _save(fig, "confusion_matrices.png")


def plot_roc(models: dict, X_test, y_test):
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, m in models.items():
        fpr, tpr, _ = roc_curve(y_test, m.predict_proba(X_test)[:, 1])
        ax.plot(fpr, tpr, label=name)
    ax.plot([0, 1], [0, 1], "k--")
    ax.set(title="ROC curves (tuned models)", xlabel="False positive rate",
           ylabel="True positive rate")
    ax.legend()
    _save(fig, "roc_curves.png")


def plot_before_after(before, after):
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for a, metric in zip(ax, ["Accuracy", "F1 Score"]):
        idx = np.arange(len(before))
        a.bar(idx - 0.2, before[metric], 0.4, label="Before tuning")
        a.bar(idx + 0.2, after[metric], 0.4, label="After tuning")
        a.set_xticks(idx)
        a.set_xticklabels(before.index, rotation=20)
        a.set_ylim(0.85, 1.01)
        a.set_title(f"{metric}: before vs after tuning")
        a.legend()
    _save(fig, "before_vs_after.png")
'''

files["src/predict.py"] = r'''"""Naye patient ka cancer risk nikalna.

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
'''

files["main.py"] = r'''"""Poora pipeline ek command se:  python main.py"""
import logging
import joblib

from src.config import LOGS_DIR, MODELS_DIR
from src.data_loader import get_split
from src.train import train_baselines
from src.tune import tune_models
from src.evaluate import evaluate_models, save_comparison
from src import visualize as viz

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.FileHandler(LOGS_DIR / "run.log", mode="w", encoding="utf-8"),
              logging.StreamHandler()])
log = logging.getLogger("main")


def main():
    log.info("STEP 1: data load + split")
    X_train, X_test, y_train, y_test = get_split()
    log.info("Train: %s | Test: %s", X_train.shape, X_test.shape)

    log.info("STEP 2: baseline training")
    baseline = train_baselines(X_train, y_train)
    before = evaluate_models(baseline, X_test, y_test)

    log.info("STEP 3: fine tuning (GridSearchCV)")
    tuned_info = tune_models(X_train, y_train)
    tuned = {n: v["model"] for n, v in tuned_info.items()}
    after = evaluate_models(tuned, X_test, y_test)

    log.info("STEP 4: comparison")
    table = save_comparison(before, after)
    print("\n===== BEFORE TUNING =====\n", before)
    print("\n===== AFTER TUNING =====\n", after)
    print("\n===== COMPARISON =====\n", table[["F1 Score (before)", "F1 Score (after)", "F1 gain"]])

    best_name = max(tuned_info, key=lambda n: tuned_info[n]["cv_score"])
    joblib.dump(tuned[best_name], MODELS_DIR / "best_model.pkl")
    log.info("Best model (by CV F1): %s -> saved models/best_model.pkl", best_name)

    log.info("STEP 5: plots")
    scaler = tuned["Logistic Regression"].named_steps["scaler"]
    viz.plot_sigmoid_and_loss(tuned["Sigmoid (scratch)"], X_test, y_test)
    viz.plot_pca(scaler.transform(X_train), scaler.transform(X_test), y_train, y_test)
    viz.plot_confusion_matrices(tuned, X_test, y_test)
    viz.plot_roc(tuned, X_test, y_test)
    viz.plot_before_after(before, after)

    log.info("DONE. Results: results/ folder | Models: models/ folder")
    print(f"\nBest model: {best_name}")
    print("Ab try karo: python -m src.predict")


if __name__ == "__main__":
    main()
'''

files["README.md"] = r'''# Cancer Prediction - Model Training & Fine Tuning

Dataset: Breast Cancer Wisconsin (569 patients, 30 features)
Models: Linear Regression (thresholded), Logistic Regression, PCA + Logistic, Sigmoid (from scratch)
Metrics: Accuracy, Precision, Recall, F1 Score, ROC-AUC
Fine tuning: GridSearchCV (5-fold stratified CV, scoring = F1)

Run:
    pip install -r requirements.txt
    python main.py
    python -m src.predict

Educational project only, not a medical diagnosis tool.
'''

for rel, content in files.items():
    p = Path(rel)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    print("written:", rel)

print("\nSab files ban gayi! Ab chalao: python main.py")