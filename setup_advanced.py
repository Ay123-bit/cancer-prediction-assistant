from pathlib import Path

files = {}

files["src/advanced.py"] = r'''"""Advanced ML: naye models, cross-validation, random search, ensembles,
feature importance aur medical threshold tuning."""
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.ensemble import (GradientBoostingClassifier, RandomForestClassifier,
                              StackingClassifier, VotingClassifier)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, fbeta_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_val_predict, cross_validate)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.config import CV_FOLDS, METRICS_DIR, MODELS_DIR, PLOTS_DIR, RANDOM_STATE
from src.preprocessing import make_scaler
from src.train import slug

log = logging.getLogger(__name__)
LEGACY = ["Linear Regression", "Logistic Regression", "PCA + Logistic", "Sigmoid (scratch)"]


def _pipe(clf):
    return Pipeline([("scaler", make_scaler()), ("clf", clf)])


def _cv():
    return StratifiedKFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)


# ---------------------------------------------------------------- models
def advanced_models() -> dict:
    return {
        "Random Forest": _pipe(RandomForestClassifier(random_state=RANDOM_STATE)),
        "Gradient Boosting": _pipe(GradientBoostingClassifier(random_state=RANDOM_STATE)),
        "SVM (RBF)": _pipe(SVC(probability=True, random_state=RANDOM_STATE)),
        "KNN": _pipe(KNeighborsClassifier()),
        "Neural Net (MLP)": _pipe(MLPClassifier(max_iter=2000, random_state=RANDOM_STATE)),
    }


SEARCH_SPACES = {
    "Random Forest": {
        "clf__n_estimators": randint(100, 400),
        "clf__max_depth": [None, 4, 6, 8, 12],
        "clf__min_samples_split": randint(2, 10),
        "clf__max_features": ["sqrt", "log2"],
    },
    "Gradient Boosting": {
        "clf__n_estimators": randint(100, 300),
        "clf__learning_rate": uniform(0.02, 0.2),
        "clf__max_depth": randint(2, 5),
        "clf__subsample": uniform(0.7, 0.3),
    },
    "SVM (RBF)": {
        "clf__C": loguniform(0.1, 100),
        "clf__gamma": loguniform(1e-4, 1e-1),
    },
    "KNN": {
        "clf__n_neighbors": randint(3, 21),
        "clf__weights": ["uniform", "distance"],
    },
    "Neural Net (MLP)": {
        "clf__hidden_layer_sizes": [(32,), (64,), (64, 32), (128, 64)],
        "clf__alpha": loguniform(1e-5, 1e-1),
        "clf__learning_rate_init": loguniform(1e-3, 1e-2),
    },
}


def load_legacy_tuned() -> dict:
    """main.py se bane tuned models (Linear, Logistic, PCA, Sigmoid) load karta hai."""
    out = {}
    for name in LEGACY:
        path = MODELS_DIR / f"tuned_{slug(name)}.pkl"
        if not path.exists():
            raise FileNotFoundError("Pehle 'python main.py' chalao, phir ye script.")
        out[name] = joblib.load(path)
    return out


def tune_advanced(X_train, y_train, n_iter=15):
    """RandomizedSearchCV: har naye model ke liye best hyperparameters."""
    tuned, params = {}, {}
    for name, pipe in advanced_models().items():
        log.info("Random search: %s", name)
        rs = RandomizedSearchCV(pipe, SEARCH_SPACES[name], n_iter=n_iter, scoring="f1",
                                cv=_cv(), n_jobs=-1, random_state=RANDOM_STATE)
        rs.fit(X_train, y_train)
        tuned[name] = rs.best_estimator_
        params[name] = {"best_params": rs.best_params_, "cv_f1": round(float(rs.best_score_), 4)}
        joblib.dump(rs.best_estimator_, MODELS_DIR / f"adv_{slug(name)}.pkl")
        log.info("  CV F1 = %.4f", rs.best_score_)
    return tuned, params


def build_ensembles(tuned: dict, X_train, y_train) -> dict:
    """Voting (average) aur Stacking (meta-model) ensembles."""
    members = [("lr", _pipe(LogisticRegression(max_iter=3000))),
               ("svm", clone(tuned["SVM (RBF)"])),
               ("rf", clone(tuned["Random Forest"])),
               ("gb", clone(tuned["Gradient Boosting"]))]
    vote = VotingClassifier(members, voting="soft")
    stack = StackingClassifier(members, final_estimator=LogisticRegression(max_iter=3000),
                               cv=CV_FOLDS, stack_method="predict_proba")
    ens = {"Voting Ensemble": vote, "Stacking Ensemble": stack}
    for name, m in ens.items():
        m.fit(X_train, y_train)
        joblib.dump(m, MODELS_DIR / f"adv_{slug(name)}.pkl")
    return ens


# ---------------------------------------------------------- leaderboard
def leaderboard(models: dict, X_all, y_all, X_test, y_test) -> pd.DataFrame:
    """5-fold CV (poore data par) + test set metrics, sab models ke liye."""
    rows = {}
    for name, m in models.items():
        cv = cross_validate(clone(m), X_all, y_all, cv=_cv(), n_jobs=-1,
                            scoring=["accuracy", "f1", "recall", "roc_auc"])
        pred = m.predict(X_test)
        rows[name] = {
            "CV Acc": cv["test_accuracy"].mean(),
            "CV F1": cv["test_f1"].mean(),
            "CV F1 ±": cv["test_f1"].std(),
            "Test Acc": accuracy_score(y_test, pred),
            "Test F1": f1_score(y_test, pred),
            "Test Recall": recall_score(y_test, pred),
            "Test AUC": roc_auc_score(y_test, m.predict_proba(X_test)[:, 1]),
        }
    df = pd.DataFrame(rows).T.sort_values("CV F1", ascending=False).round(4)
    df.to_csv(METRICS_DIR / "advanced_leaderboard.csv")
    return df


# --------------------------------------------------- threshold tuning
def tune_threshold(model, X_train, y_train, X_test, y_test, beta=2.0):
    """Cancer miss karna sabse bura hai, isliye F-beta (beta=2, recall ko zyada weight)
    ke hisaab se threshold train data ke out-of-fold predictions par chunte hain."""
    oof = cross_val_predict(clone(model), X_train, y_train, cv=_cv(),
                            method="predict_proba", n_jobs=-1)[:, 1]
    ths = np.linspace(0.05, 0.95, 91)
    scores = [fbeta_score(y_train, (oof >= t).astype(int), beta=beta) for t in ths]
    best_t = float(ths[int(np.argmax(scores))])
    proba = model.predict_proba(X_test)[:, 1]
    y = np.asarray(y_test)

    def report(t):
        pred = (proba >= t).astype(int)
        return {"threshold": round(float(t), 2),
                "accuracy": round(accuracy_score(y, pred), 4),
                "precision": round(precision_score(y, pred, zero_division=0), 4),
                "recall": round(recall_score(y, pred), 4),
                "f1": round(f1_score(y, pred), 4),
                "missed_cancers": int(((y == 1) & (pred == 0)).sum()),
                "false_alarms": int(((y == 0) & (pred == 1)).sum())}

    return best_t, report(0.5), report(best_t), ths, scores


# ----------------------------------------------------------------- plots
def plot_leaderboard(df):
    d = df.sort_values("CV F1")
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(d.index, d["CV F1"], xerr=d["CV F1 ±"], color="teal", alpha=.8, capsize=3)
    ax.set_xlim(d["CV F1"].min() - 0.03, 1.0)
    ax.set(title="Model leaderboard: 5-fold CV F1 (mean ± std)", xlabel="F1 Score")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "adv_leaderboard.png", dpi=130)
    plt.close(fig)


def plot_best_model_analysis(model, name, X_test, y_test, ths, scores, best_t):
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))

    imp = permutation_importance(model, X_test, y_test, scoring="f1", n_repeats=10,
                                 random_state=RANDOM_STATE, n_jobs=-1)
    s = pd.Series(imp.importances_mean, index=X_test.columns).nlargest(10).sort_values()
    ax[0].barh(s.index, s.values, color="darkorange")
    ax[0].set_title(f"Top 10 important features\n({name})")
    ax[0].set_xlabel("Drop in F1 when shuffled")

    ax[1].plot(ths, scores, color="purple")
    ax[1].axvline(0.5, ls="--", c="gray", label="default 0.5")
    ax[1].axvline(best_t, ls="--", c="red", label=f"chosen {best_t:.2f}")
    ax[1].set(title="Threshold tuning (F2 score)", xlabel="Threshold", ylabel="F2 (recall-focused)")
    ax[1].legend()

    frac, mean_p = calibration_curve(y_test, model.predict_proba(X_test)[:, 1],
                                     n_bins=6, strategy="quantile")
    ax[2].plot(mean_p, frac, marker="o", label=name)
    ax[2].plot([0, 1], [0, 1], "k--", label="perfect")
    ax[2].set(title="Calibration: kya probability bharose ki hai?",
              xlabel="Predicted probability", ylabel="Actual cancer fraction")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "adv_best_model_analysis.png", dpi=130)
    plt.close(fig)
'''

files["advanced_main.py"] = r'''"""Advanced pipeline:  python advanced_main.py   (pehle python main.py chala lena)"""
import os
import warnings
os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore")

import json
import logging
import joblib
import pandas as pd

from src.config import LOGS_DIR, METRICS_DIR, MODELS_DIR
from src.data_loader import get_split
from src import advanced as adv

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s | %(message)s",
    handlers=[logging.FileHandler(LOGS_DIR / "advanced_run.log", mode="w", encoding="utf-8"),
              logging.StreamHandler()])
log = logging.getLogger("advanced")


def main():
    log.info("STEP 1: data split")
    X_train, X_test, y_train, y_test = get_split()
    X_all = pd.concat([X_train, X_test])
    y_all = pd.concat([y_train, y_test])

    log.info("STEP 2: purane tuned models load (Linear, Logistic, PCA, Sigmoid)")
    models = dict(adv.load_legacy_tuned())

    log.info("STEP 3: naye models + RandomizedSearchCV (RF, GB, SVM, KNN, MLP)")
    tuned_adv, params = adv.tune_advanced(X_train, y_train, n_iter=15)
    models.update(tuned_adv)

    log.info("STEP 4: Voting + Stacking ensembles")
    models.update(adv.build_ensembles(tuned_adv, X_train, y_train))

    log.info("STEP 5: leaderboard (5-fold CV + test)")
    board = adv.leaderboard(models, X_all, y_all, X_test, y_test)
    print("\n================ LEADERBOARD (sorted by CV F1) ================")
    print(board.to_string())
    best_name = board.index[0]
    best_model = models[best_name]
    log.info("Best model: %s", best_name)

    log.info("STEP 6: medical threshold tuning (best model par)")
    best_t, default_rep, tuned_rep, ths, scores = adv.tune_threshold(
        best_model, X_train, y_train, X_test, y_test)
    print(f"\n===== THRESHOLD TUNING: {best_name} =====")
    print("Default 0.5   :", default_rep)
    print(f"Tuned {best_t:.2f}   :", tuned_rep)

    log.info("STEP 7: plots")
    adv.plot_leaderboard(board)
    adv.plot_best_model_analysis(best_model, best_name, X_test, y_test, ths, scores, best_t)

    joblib.dump(best_model, MODELS_DIR / "advanced_best_model.pkl")
    with open(METRICS_DIR / "advanced_summary.json", "w") as f:
        json.dump({"best_model": best_name, "chosen_threshold": best_t,
                   "at_default_threshold": default_rep, "at_tuned_threshold": tuned_rep,
                   "search_results": params}, f, indent=2, default=str)

    print("\nDONE. Dekho: results/plots/adv_*.png , results/metrics/advanced_*.csv/json")


if __name__ == "__main__":
    main()
'''

for rel, content in files.items():
    p = Path(rel)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    print("written:", rel)

print("\nAdvanced files ban gayi! Ab chalao: python advanced_main.py")