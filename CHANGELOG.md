# Changelog

All notable changes to this project are documented here, following [Keep a Changelog](https://keepachangelog.com/).

## [Unreleased] - 2026-11-01

### Added
- `report/progress_report.tex`: full-length progress report (background, RV definition and terminology, data sources and samples, detailed EDA, per-model inputs/outputs/code, results, per-fold errors, RV measurement-noise floor, full results appendix).
- `scripts/make_report_tables.py`: generates the report's full CV results and per-fold MSE tables from `results/`.
- `notebooks/EDA.ipynb`: distributions, feature–target relations, correlation/VIF, Yeo-Johnson vs scaling CV check, PCA, and EDA→modeling decision table.
- `notebooks/final_project.ipynb` skeleton (sections A–F, runnable setup cells), `report/report.tex` and `slides/outline.md` skeletons following the PRD.

## [0.1.0] - 2026-11-01

### Added
- Weekly volatility dataset pipeline, leakage-safe features and pinned data manifest.
- README as project documentation with header figure.
