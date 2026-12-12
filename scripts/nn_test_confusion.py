"""Refit the best configuration of each NN feature space (MLP and CNN x 4 spaces) on 1990-2018, score 2019+ once,
and build volatility-regime confusion matrices (low / mid / high log RV, tercile cut-offs from the development set).

Reuses the model and training code of notebooks/neural_network.ipynb (cells 1-17 and 40) so nothing is redefined.
Run from the repo root:  .venv/bin/python scripts/nn_test_confusion.py
"""
import json
import logging
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT / "notebooks")
nb = json.load(open("neural_network.ipynb"))
ns: dict = {}
for i in (1, 3, 7, 9, 11, 13, 15, 17, 40):
    exec("".join(nb["cells"][i]["source"]), ns)
log = logging.getLogger("nn_test_confusion")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

np, pd, plt = ns["np"], ns["pd"], ns["plt"]
from joblib import Parallel, delayed  # noqa: E402

data, train, FEATURES, TARGET = ns["data"], ns["train"], ns["FEATURES"], ns["TARGET"]
X_all, y_all = data[FEATURES], data[TARGET].to_numpy()
dev_idx = np.arange(ns["MAX_LOOKBACK"] - 1, len(train))
test_idx = np.arange(len(train), len(data))
y_te = y_all[test_idx]

grid = pd.read_csv(ROOT / "results/nn_cv_results.csv")
summ = grid.groupby(["approach", "space", "lambda"])[["train_mse", "val_mse", "val_r2"]].mean().reset_index()
best = summ.loc[summ.groupby(["approach", "space"]).val_mse.idxmin()].reset_index(drop=True)


def job(approach, space, lam, seed):
    rep, L, net = ns["NN_SPACES"][(approach, space)]
    (p,), _ = ns["fit_predict"](net, rep, L, X_all, y_all, dev_idx, [test_idx], "full", l2=lam, seed=seed)
    return approach, space, seed, p


jobs = [(r.approach, r.space, r["lambda"], s) for _, r in best.iterrows() for s in ns["SEEDS"]]
log.info("refitting %d models (%d configs x %d seeds)", len(jobs), len(best), len(ns["SEEDS"]))
out = Parallel(n_jobs=ns["N_JOBS"])(delayed(job)(*j) for j in jobs)
preds = {}
for a, s, seed, p in out:
    preds.setdefault((a, s), []).append(p)
pred_mean = {k: np.mean(v, axis=0) for k, v in preds.items()}
best["test_mse"] = [float(np.mean((pred_mean[(r.approach, r.space)] - y_te) ** 2)) for _, r in best.iterrows()]
best.to_csv(ROOT / "results/nn_best_per_space.csv", index=False)
log.info("\n%s", best.round(4).to_string())

pd.DataFrame({"week_end": data.date.iloc[test_idx].dt.date.values, "y": y_te,
              **{f"{a} {s.split(' ')[0]}": pred_mean[(a, s)] for a, s in pred_mean}}).to_csv(
    ROOT / "results/nn_test_predictions.csv", index=False)

# regimes: terciles of the development-set target
q1, q2 = np.quantile(train[TARGET], [1 / 3, 2 / 3])
labels = ["low", "mid", "high"]
cut = lambda v: pd.Categorical(np.digitize(v, [q1, q2]), categories=[0, 1, 2]).rename_categories(labels)
fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
for ax, (_, r) in zip(axes.ravel(), best.sort_values(["approach", "space"], ascending=[False, True]).iterrows()):
    cm = pd.crosstab(cut(y_te), cut(pred_mean[(r.approach, r.space)]), dropna=False).reindex(
        index=labels, columns=labels, fill_value=0)
    acc = np.trace(cm.values) / cm.values.sum()
    ax.imshow(cm.values, cmap="Blues")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm.values[i, j], ha="center", va="center",
                    color="white" if cm.values[i, j] > cm.values.max() / 2 else "black")
    ax.set_xticks(range(3), labels); ax.set_yticks(range(3), labels)
    ax.set_xlabel("predicted regime"); ax.set_ylabel("actual regime")
    ax.set_title(f"{r.approach} {r.space.split(':')[0]} (λ={r['lambda']:g})\naccuracy {acc:.2f}, test MSE {r.test_mse:.3f}",
                 fontsize=9)
    log.info("%s %s regime accuracy %.3f", r.approach, r.space, acc)
fig.suptitle(f"Test 2019+: volatility regime confusion matrices (terciles of 1990–2018 log RV: "
             f"RV < {np.exp(q1):.1%} low, > {np.exp(q2):.1%} high)", fontsize=11)
fig.tight_layout()
fig.savefig(ROOT / "figures/nn_confusion_regimes.png", dpi=120)
log.info("saved figures/nn_confusion_regimes.png")
