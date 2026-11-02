import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.features import CORE_FEATURES
from src.transforms import (
    KNN_CORE5,
    MODELS,
    REG_GRIDS,
    SPACES,
    MLPSeedEnsemble,
    make_pipeline,
)


@pytest.fixture(scope="module")
def xy():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(200, 4))
    # correlated columns so PCA keeps fewer than 14 components
    X = pd.DataFrame(base @ rng.normal(size=(4, 14)) + 0.1 * rng.normal(size=(200, 14)), columns=CORE_FEATURES)
    y = pd.Series(X["lrv_1w"] * 0.5 + rng.normal(scale=0.1, size=200))
    return X, y


def test_reg_grids_have_six_values_each_and_72_combinations():
    assert set(REG_GRIDS) == set(MODELS) == {"ridge", "knn", "mlp"}
    assert all(len(v) == 6 for v in REG_GRIDS.values())
    assert len(SPACES) == 4
    assert sum(len(v) for v in REG_GRIDS.values()) * len(SPACES) == 72


def test_knn_core5_is_subset_of_core_features():
    assert len(KNN_CORE5) == 5 and set(KNN_CORE5) <= set(CORE_FEATURES)


@pytest.mark.parametrize("model", ["ridge", "knn", "mlp"])
@pytest.mark.parametrize("space", ["Z0", "Z1", "Z2", "Z3"])
def test_every_pipeline_fits_and_predicts(xy, model, space):
    X, y = xy
    reg = REG_GRIDS[model][1]
    pipe = make_pipeline(model, space, reg)
    assert isinstance(pipe, Pipeline)
    pipe.fit(X.iloc[:150], y.iloc[:150])
    pred = pipe.predict(X.iloc[150:])
    assert pred.shape == (50,) and np.isfinite(pred).all()


def test_ridge_polynomial_dimensions(xy):
    X, y = xy
    z1 = make_pipeline("ridge", "Z1", 1.0)
    z2 = make_pipeline("ridge", "Z2", 1.0)
    assert z1[:-1].fit_transform(X, y).shape[1] == 119
    assert z2[:-1].fit_transform(X, y).shape[1] == 679


def test_ridge_z3_is_pca_then_poly(xy):
    X, y = xy
    z3 = make_pipeline("ridge", "Z3", 1.0)
    names = [type(s).__name__ for _, s in z3.steps]
    assert names.index("PCA") < names.index("PolynomialFeatures")
    assert z3[:-1].fit_transform(X, y).shape[1] < 119


def test_knn_spaces(xy):
    X, y = xy
    z1 = make_pipeline("knn", "Z1", 5)
    assert z1[:-1].fit_transform(X, y).shape[1] < 14
    z2 = make_pipeline("knn", "Z2", 5)
    assert z2[:-1].fit_transform(X, y).shape[1] == z2.named_steps["kmeans"].n_clusters
    z3 = make_pipeline("knn", "Z3", 5)
    assert z3[:-1].fit_transform(X, y).shape[1] <= 20  # 5 features -> poly2 gives 20 -> PCA keeps fewer


def test_knn_reg_value_is_k(xy):
    assert make_pipeline("knn", "Z0", 40).named_steps["knn"].n_neighbors == 40


@pytest.mark.parametrize("space,layers", [("Z0", (64,)), ("Z1", (64, 64)), ("Z2", (64, 64, 64)), ("Z3", (64, 64))])
def test_mlp_depth_per_space(space, layers):
    mlp = make_pipeline("mlp", space, 1e-3).named_steps["mlp"]
    assert isinstance(mlp, MLPSeedEnsemble)
    assert mlp.hidden_layer_sizes == layers and mlp.alpha == 1e-3


def test_mlp_z3_has_polynomial_input():
    names = [type(s).__name__ for _, s in make_pipeline("mlp", "Z3", 1e-3).steps]
    assert "PolynomialFeatures" in names


def test_mlp_seed_ensemble_is_deterministic(xy):
    X, y = xy
    a = MLPSeedEnsemble(hidden_layer_sizes=(8,), alpha=1e-3, n_seeds=2, max_iter=50).fit(X, y).predict(X)
    b = MLPSeedEnsemble(hidden_layer_sizes=(8,), alpha=1e-3, n_seeds=2, max_iter=50).fit(X, y).predict(X)
    np.testing.assert_allclose(a, b)


def test_unknown_names_raise():
    with pytest.raises(ValueError):
        make_pipeline("svm", "Z0", 1.0)
    with pytest.raises(ValueError):
        make_pipeline("ridge", "Z9", 1.0)
