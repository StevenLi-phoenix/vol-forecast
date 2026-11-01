"""Plot weekly realised volatility with the train/validation vs test split (figures/rv_timeseries.png)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TEST_START = pd.Timestamp("2019-01-01")


def main() -> None:
    w = pd.read_csv(ROOT / "data" / "processed" / "weekly.csv", index_col=0, parse_dates=True)
    rv = np.exp(w["lrv_1w"]) * 100
    fig, ax = plt.subplots(figsize=(12, 4.2), dpi=150)
    ax.plot(w.index, rv, lw=0.9, color="#1f4e79")
    ax.axvspan(TEST_START, w.index[-1], color="#f2b134", alpha=0.18, lw=0)
    ax.set_yscale("log")
    ax.set_xlim(w.index[0], w.index[-1])
    ax.set_ylabel("Annualised weekly realised volatility (%)")
    ax.set_title("US equity market weekly realised volatility, 1990–2026", loc="left", fontsize=12)
    ax.text(w.index[0], ax.get_ylim()[1] * 0.82, "train / validation", color="#1f4e79", fontsize=9)
    ax.text(TEST_START, ax.get_ylim()[1] * 0.82, " test", color="#a06a00", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out = ROOT / "figures" / "rv_timeseries.png"
    fig.savefig(out)
    print(out)


if __name__ == "__main__":
    main()
