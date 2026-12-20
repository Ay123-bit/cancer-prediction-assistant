"""Saari settings ek jagah: paths, seed, split, cross-validation."""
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
