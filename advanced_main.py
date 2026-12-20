"""Advanced pipeline:  python advanced_main.py   (pehle python main.py chala lena)"""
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
