"""Saare models: Linear, Logistic, PCA+Logistic, aur scratch Sigmoid."""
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
