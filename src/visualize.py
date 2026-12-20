"""Saare plots results/plots me save hote hain."""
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
