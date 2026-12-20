"""Preprocessing helpers: scaling aur PCA."""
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
