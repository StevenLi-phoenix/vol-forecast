# Changelog

All notable changes to this project are documented here, following [Keep a Changelog](https://keepachangelog.com/).

## [Unreleased] - 2026-11-01

### Added
- Z0–Z3 pipelines for Ridge, KNN and MLP (`src/transforms.py`), with a seed-averaged MLP.
- Walk-forward CV, metrics, baselines, 72-model grid and one-shot test scoring (`src/evaluate.py`).
- `scripts/run_grid.py` writes `report/grid_results.csv` and `report/baseline_results.csv`.
- `notebooks/final_project.ipynb` skeleton (sections A–F, runnable setup/baselines/grid cells), `report/report.tex` and `slides/outline.md` skeletons.
- Tests for transforms and evaluation (45 total).

## [0.1.0] - 2026-11-01

### Added
- Weekly volatility dataset pipeline, leakage-safe features and pinned data manifest.
- README as project documentation with header figure.
