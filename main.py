"""Poora pipeline ek command se:  python main.py"""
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
