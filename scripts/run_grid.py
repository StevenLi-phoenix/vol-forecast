"""Run the 72-model walk-forward grid and the baselines on the training period (never touches the test set).

Writes report/grid_results.csv and report/baseline_results.csv.
"""
import logging
from pathlib import Path

import pandas as pd

from src.evaluate import baseline_scores, run_grid, split_train_test

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("run_grid")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    weekly = pd.read_csv(ROOT / "data" / "processed" / "weekly.csv", index_col=0, parse_dates=True)
    out = ROOT / "report"
    out.mkdir(exist_ok=True)

    base = baseline_scores(split_train_test(weekly)[0])
    base.to_csv(out / "baseline_results.csv", index=False)
    log.info("baselines:\n%s", base[["model", "train_mse", "val_mse", "val_r2"]].to_string(index=False))

    res = run_grid(weekly)
    res.to_csv(out / "grid_results.csv", index=False)
    best = res.loc[res.groupby("model")["val_mse"].idxmin(), ["model", "space", "reg", "val_mse", "val_r2"]]
    log.info("best per model:\n%s", best.to_string(index=False))


if __name__ == "__main__":
    main()
