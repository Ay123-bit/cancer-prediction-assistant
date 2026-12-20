"""Dataset load karna, train/test split karna aur save karna."""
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
