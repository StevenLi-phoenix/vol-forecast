"""Z0-Z3 feature spaces as sklearn Pipelines (PRD: 3 models x 4 spaces x 6 regularisation values)."""
import logging
from typing import Sequence

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

log = logging.getLogger(__name__)

MODELS = ("ridge", "knn", "mlp")
SPACES = ("Z0", "Z1", "Z2", "Z3")
REG_GRIDS: dict[str, list] = {
    "ridge": [1e-3, 1e-2, 1e-1, 1, 10, 100],  # lambda
    "knn": [1, 5, 15, 40, 80, 160],  # k
    "mlp": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1],  # L2 weight decay
}
KNN_CORE5 = ["lrv_1w", "lrv_4w", "lrv_12w", "lvix", "neg_ret_1w"]
PCA_VARIANCE = 0.90
KMEANS_CLUSTERS = 8
MLP_WIDTH = 64
MLP_DEPTH = {"Z0": 1, "Z1": 2, "Z2": 3, "Z3": 2}  # Z3 additionally gets quadratic-polynomial input
MLP_SEEDS = 3
RANDOM_STATE = 0


class MLPSeedEnsemble(BaseEstimator, RegressorMixin):
    """MLPRegressor averaged over several seeds (PRD risk: same alpha, unstable results).

    The target is standardised internally; early stopping is on.
    """

    def __init__(self, hidden_layer_sizes=(MLP_WIDTH,), alpha=1e-4, n_seeds=MLP_SEEDS, max_iter=500):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.n_seeds = n_seeds
        self.max_iter = max_iter

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        self.y_mean_, self.y_std_ = y.mean(), y.std() or 1.0
        z = (y - self.y_mean_) / self.y_std_
        self.models_ = [
            MLPRegressor(
                hidden_layer_sizes=self.hidden_layer_sizes,
                alpha=self.alpha,
                early_stopping=True,
                max_iter=self.max_iter,
                random_state=RANDOM_STATE + s,
            ).fit(X, z)
            for s in range(self.n_seeds)
        ]
        return self

    def predict(self, X):
        z = np.mean([m.predict(X) for m in self.models_], axis=0)
        return z * self.y_std_ + self.y_mean_


def _poly(degree: int) -> tuple:
    return (f"poly{degree}", PolynomialFeatures(degree=degree, include_bias=False))


def _core5_scaler() -> tuple:
    return ("core5", ColumnTransformer([("s", StandardScaler(), KNN_CORE5)], remainder="drop"))


def _steps(model_name: str, space: str, reg_value: float) -> list:
    scale = ("scale", StandardScaler())
    if model_name == "ridge":
        head = ("ridge", Ridge(alpha=reg_value))
        return {
            "Z0": [scale, head],
            "Z1": [scale, _poly(2), ("rescale", StandardScaler()), head],
            "Z2": [scale, _poly(3), ("rescale", StandardScaler()), head],
            # PCA first removes the collinearity between the RV lags, then the polynomial lifts the few components
            "Z3": [scale, ("pca", PCA(PCA_VARIANCE, random_state=RANDOM_STATE)), _poly(2),
                   ("rescale", StandardScaler()), head],
        }[space]
    if model_name == "knn":
        head = ("knn", KNeighborsRegressor(n_neighbors=int(reg_value)))
        return {
            "Z0": [scale, head],
            "Z1": [scale, ("pca", PCA(PCA_VARIANCE, random_state=RANDOM_STATE)), head],
            "Z2": [scale, ("kmeans", KMeans(KMEANS_CLUSTERS, n_init=10, random_state=RANDOM_STATE)), head],
            "Z3": [_core5_scaler(), _poly(2), ("rescale", StandardScaler()),
                   ("pca", PCA(PCA_VARIANCE, random_state=RANDOM_STATE)), head],
        }[space]
    layers = (MLP_WIDTH,) * MLP_DEPTH[space]
    head = ("mlp", MLPSeedEnsemble(hidden_layer_sizes=layers, alpha=reg_value))
    if space == "Z3":
        return [scale, _poly(2), ("rescale", StandardScaler()), head]
    return [scale, head]


def make_pipeline(model_name: str, space: str, reg_value: float) -> Pipeline:
    """model_name in {ridge, knn, mlp}; space in {Z0, Z1, Z2, Z3}; reg_value = alpha / k.

    Every scaler, polynomial, PCA and K-means step lives inside the Pipeline, so cross-validation fits
    them on the training fold only.
    """
    if model_name not in MODELS:
        raise ValueError(f"unknown model {model_name!r}; expected one of {MODELS}")
    if space not in SPACES:
        raise ValueError(f"unknown space {space!r}; expected one of {SPACES}")
    return Pipeline(_steps(model_name, space, reg_value))
