# Linear regression family & tree-based methods (Xi Lu)

`linear_trees.ipynb` — executed notebook, outputs visible. Run from `notebooks/`. It reads the raw daily files in
`data/raw/` (produced by `scripts/build_dataset.py`, not tracked in git — see `data/MANIFEST.json`) and writes
`results/` and `figures/`. It rebuilds its own weekly feature table (`results/weekly_features_linear_trees.csv`)
and does **not** touch the shared `data/processed/weekly.csv`; the shared columns are identical. Runtime ≈ 3 min
(numpy, pandas, scipy, scikit-learn ≥ 1.3, matplotlib, joblib).

* Sections 2–4: data pipeline, leakage checks, walk-forward CV (`TimeSeriesSplit(5, gap=1)` on 1990–2018) and
  the `cv_eval` / `run_grid` harness. The MLP notebook can reuse these so all results share one table.
* Section 7: linear family — 114 models (ridge on 6 feature spaces, lasso/elastic net, Huber, LAD, FWLS,
  kernel ridge, PCR/PLS; approved by Prof. Sellie on Nov 8).
* Section 8: trees — 72 models (pruned tree, random forest, gradient boosting × 4 spaces × 6 values).
  **Pending Sellie's approval.**
* Section 9: KNN — 24 models, course-approved fallback for the third model.
* Test set (2019→) is locked: `RUN_TEST = False` until all three model families are selected.

Results: `results/linear_tree_knn_cv_results.csv` (all configurations, train/val metrics),
`results/oof_predictions.csv` (walk-forward predictions of the selected models).
Chinese methods/results review: `report/linear_trees_review_zh.pdf`.

Data note: the committed outputs were produced from the Aug/Sep 2026 raw downloads (French data to 2026-08-31);
re-run after `scripts/build_dataset.py` refreshes `data/raw/` to pick up the latest sample.
