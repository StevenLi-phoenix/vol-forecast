"""One comparison table for the four methods (Linear, Trees, MLP, CNN) and a confusion matrix per method.

Linear and tree test predictions are refit here with the configurations selected in notebooks/final_project.ipynb
(LAD λ=0.01 on standardized raw features; random forest + linear index, max_features=0.25). MLP/CNN test predictions
come from results/nn_test_predictions.csv (scripts/nn_test_confusion.py). For the confusion matrices the log RV is cut
into 10 classes at the deciles of the 1990-2018 development target; class 0 = calmest, 9 = most volatile.
Run from the repo root:  .venv/bin/python scripts/compare_four_methods.py
"""
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import QuantileRegressor, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("compare")
ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
SEED = 0
FEATURES = ["lrv_1w", "lrv_4w", "lrv_12w", "lvix", "vrp", "ret_1w", "ret_4w", "neg_ret_1w", "max_abs_ret",
            "lrv_smb", "lrv_hml", "lrv_rmw", "lrv_cma", "lrv_mom"]


class LinearIndex(BaseEstimator, TransformerMixin):
    """Same as final_project.ipynb: append the prediction of a ridge fitted on the training data."""

    def __init__(self, alpha=10.0):
        self.alpha = alpha

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.sc_ = StandardScaler().fit(X)
        self.m_ = Ridge(alpha=self.alpha).fit(self.sc_.transform(X), y)
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        return np.column_stack([X, self.m_.predict(self.sc_.transform(X))])


w = pd.read_csv(RES / "weekly_features_linear_trees.csv", parse_dates=["week_end"], index_col="week_end")
dev, test = w[w.index <= "2018-12-31"], w[w.index > "2018-12-31"]
X, y = dev[FEATURES], dev["y"]
pipes = {
    "Linear (LAD, λ=0.01)": Pipeline([("scale", StandardScaler()),
                                      ("m", QuantileRegressor(quantile=.5, alpha=0.01, solver="highs"))]),
    "Trees (random forest + linear index, m=0.25p)": Pipeline(
        [("lin", LinearIndex(10.0)), ("m", RandomForestRegressor(n_estimators=300, max_features=0.25,
                                                                 min_samples_leaf=5, random_state=SEED, n_jobs=-1))]),
}
pred = pd.DataFrame({"y": test["y"]})
for name, p in pipes.items():
    p.fit(X, y)
    pred[name] = p.predict(test[FEATURES])
nn = pd.read_csv(RES / "nn_test_predictions.csv", parse_dates=["week_end"], index_col="week_end")
nn_best = pd.read_csv(RES / "nn_best_per_space.csv")
pred["MLP (1 hidden layer, λ=0.1)"] = nn["MLP Z0"].reindex(pred.index)
pred["CNN (4-week window, 1 conv, λ=0.1)"] = nn["CNN Z0"].reindex(pred.index)
log.info("test weeks %d, NN weeks missing: %d", len(pred), int(pred.isna().any(axis=1).sum()))
pred = pred.dropna()

cv = pd.read_csv(RES / "linear_tree_knn_cv_results.csv")
sel = {list(pipes)[0]: cv[(cv.model == "LAD (median)") & (cv.space == "Z0 raw") & (cv.value == 0.01)].iloc[0],
       list(pipes)[1]: cv[(cv.model == "Random forest") & (cv.space == "T2 + linear index") & (cv.value == 0.25)].iloc[0]}
val = {k: float(r.val_mse) for k, r in sel.items()}
train_mse = {k: float(r.train_mse) for k, r in sel.items()}   # walk-forward CV means, same definition as the NN rows
z0 = lambda a: nn_best[(nn_best.approach == a) & nn_best.space.str.startswith("Z0")].iloc[0]
for a, name in [("MLP", "MLP (1 hidden layer, λ=0.1)"), ("CNN", "CNN (4-week window, 1 conv, λ=0.1)")]:
    val[name], train_mse[name] = float(z0(a).val_mse), float(z0(a).train_mse)

edges = np.quantile(y, np.linspace(0.1, 0.9, 9))
cls = lambda v: np.digitize(v, edges)
rows = []
for name in [c for c in pred.columns if c != "y"]:
    yt, yp = cls(pred["y"].values), cls(pred[name].values)
    cm = np.zeros((10, 10), int)
    np.add.at(cm, (yt, yp), 1)
    acc = np.trace(cm) / cm.sum()
    within1 = float(np.mean(np.abs(yt - yp) <= 1))
    rows.append({"method": name, "train MSE": train_mse[name], "val MSE": val[name],
                 "test MSE": float(np.mean((pred[name] - pred["y"]) ** 2)), "test accuracy (10 classes)": acc,
                 "test within ±1 class": within1})
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(cm, cmap="Blues_r")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                    color="black" if cm[i, j] > cm.max() * 0.5 else "white")
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xlabel("Predicted label"); ax.set_ylabel("Actual label")
    ax.set_title(f"Accuracy Score: {acc:.3f}", fontsize=10)
    fig.suptitle(f"Confusion matrix for {name}", fontsize=11)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    slug = name.split(" ")[0].lower()
    fig.savefig(FIG / f"confusion_{slug}.png", dpi=120)
    plt.close(fig)
    log.info("%s: acc %.3f, within±1 %.3f -> figures/confusion_%s.png", name, acc, within1, slug)
tab = pd.DataFrame(rows)
tab.to_csv(RES / "four_methods_comparison.csv", index=False)
log.info("\n%s", tab.round(4).to_string())
