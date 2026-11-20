# Linear regression family & tree-based methods (Xi Lu)

`linear_trees.ipynb` — executed notebook, outputs visible. Run from `notebooks/`; it reads `data/raw/`
and writes `data/processed/weekly.csv`, `results/` and `figures/`. Runtime ≈ 3 min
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

Data note: raw files are the Aug/Sep 2026 downloads (French data to 2026-08-31, VIX to 2026-09-22);
replace with fresh downloads before the final run.
