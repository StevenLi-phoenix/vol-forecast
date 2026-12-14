# Changelog

All notable changes to this project are documented here, following [Keep a Changelog](https://keepachangelog.com/).

## [1.0.0] - 2026-12-13

Final submission (CS-UY 4563, Fall 2026).

### Added
- `report/report.tex`: final write-up (sections A–G, full results appendix), generated from `report/doc_build/source.html` by `report/doc_build/convert.py`.
- `notebooks/final_project.ipynb`: executed A–F submission merging EDA, linear/tree/KNN and neural network notebooks, one-time test evaluation (2019+), test residual analysis and key-findings chart.
- `notebooks/linear_trees.ipynb`: linear regression family, tree-based methods and KNN on walk-forward CV.
- `notebooks/neural_network.ipynb` §7: overfitting diagnosis of the earlier 8-week MLP (capacity, learning curves, lookback and width sweeps, seed spread) with `figures/nn_overfit_*.png`.
- `notebooks/neural_network.ipynb`: 36-model grid (MLP/CNN/GRU × raw/logged/PCA × none/L1/L2/dropout) on walk-forward CV, baselines on the same folds, val-MSE-vs-regularisation figure, discussion and a locked test-set cell.
- `notebooks/EDA.ipynb`: distributions, feature–target relations, correlation/VIF, PCA, and EDA→modeling decision table.
- `scripts/compare_four_methods.py`: one table comparing Linear (LAD), Trees (random forest), MLP and CNN on train/val/test MSE (`results/four_methods_comparison.csv`) and a 10-class (decile) confusion matrix per method (`figures/confusion_{linear,trees,mlp,cnn}.png`).
- `scripts/nn_test_confusion.py`: refits the best λ of all 8 NN spaces on 1990–2018, scores 2019+ (`results/nn_best_per_space.csv`, `results/nn_test_predictions.csv`) and draws low/mid/high volatility-regime confusion matrices (`figures/nn_confusion_regimes.png`).
- `scripts/make_report_tables.py`: generates the report's full CV results table from `results/`.
- `report/progress_report.tex`: full-length progress report (background, RV definition and terminology, data sources and samples, detailed EDA, per-model inputs/outputs/code, results, full results appendix).
- `torch` in `requirements.txt` for the neural network notebook.

### Changed
- `notebooks/final_project.ipynb`: markdown narrative condensed to one-line summaries and keyword bullets (66.7k → 17.2k characters), D.2 §8 heading corrected to 8 regularisation values; re-executed end to end with identical numbers.
- `notebooks/final_project.ipynb`: D.2, E.2 and the NN parts of F.1/F.3/F.6 follow the new grid; NN test refit with 3 seeds, earlier 8-week MLP kept as a reference row.
- `notebooks/neural_network.ipynb`: NN grid redone as MLP and CNN × (untransformed + 3 transformations) × 8 L2 values = 64 models, 3 seeds, no early stopping; GRU dropped (not a course approach).
- `notebooks/EDA.ipynb`, `notebooks/final_project.ipynb`: binned-mean curve removed from the feature-vs-target plot.
- `report/report.tex`: plain-text subscripts (r_d, n_{t+1}, RV_t², R²_oos, d_j) typeset as math; `min(ret_1w, 0)` parentheses restored; appendix `n_trees` in monospace.
- `report/report.tex`: figures enlarged — wide multi-panel figures span the full text width, near-square ones stand alone at a 2.8in height cap, only two mid-width neighbours share a row.

### Removed
- HAR-OLS baseline from all notebooks, figures, `results/*.csv` and the README; the linear-model residual diagnostics now use plain OLS on all features.
- `notebooks/EDA.ipynb`, `notebooks/final_project.ipynb`: Yeo-Johnson power-transform experiment (it was never used in any model); preprocessing is `StandardScaler` only.
- `src/features.py` `assert_no_leakage`, its tests, the `build_dataset.py` call and the notebook leakage-check cells.

## [0.1.0] - 2026-11-01

### Added
- Weekly volatility dataset pipeline, leakage-safe features and pinned data manifest.
- README as project documentation with header figure.
