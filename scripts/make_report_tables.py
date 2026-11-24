"""Generate LaTeX tables for report/progress_report.tex from results/*.csv.

Usage: PYTHONPATH=. .venv/bin/python scripts/make_report_tables.py
Writes report/tables/cv_results_full.tex and report/tables/fold_mse.tex.
"""
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "report" / "tables"

# unicode in model/space names -> LaTeX
TEX = {"ρ": r"$\rho$", "γ": r"$\gamma$", "→": r"$\to$", "—": "--", "λ": r"$\lambda$", "%": r"\%",
       "_": r"\_", "&": r"\&", "#": r"\#"}

# walk-forward validation blocks of TimeSeriesSplit(5, gap=1) on 1990-2018 (see linear_trees.ipynb, Section 3)
FOLDS = [("1995-01-13", "1999-10-22"), ("1999-10-29", "2004-08-13"), ("2004-08-20", "2009-05-29"),
         ("2009-06-05", "2014-03-14"), ("2014-03-21", "2018-12-28")]


def tex(s) -> str:
    s = "" if pd.isna(s) else str(s)
    for k, v in TEX.items():
        s = s.replace(k, v)
    return s


def fmt_value(v) -> str:
    if pd.isna(v):
        return "--"
    v = float(v)
    if v == 0:
        return "0"
    if v == int(v) and abs(v) < 1e5:
        return f"{int(v)}"
    return f"{v:g}"


def full_table() -> None:
    r = pd.read_csv(RES / "linear_tree_knn_cv_results.csv")
    log.info("results: %d rows", len(r))
    best = r[r.note.isna() & (r.family != "baseline")].groupby(["model", "space"]).val_mse.transform("min")
    lines = [r"\begin{longtable}{@{}rlllrrrrrr@{}}",
             r"\caption{Every configuration evaluated so far (walk-forward CV on 1990--2018, MSE on $\log RV$). "
             r"Bold: best value of the hyperparameter within each (model, feature space) curve. "
             r"Note column: \emph{diag} = diagnostic, \emph{ext} = boosting extension (neither counted as a required model).}"
             r"\label{tab:full}\\",
             r"\toprule", r"\# & Model & Space & Param & Value & Tr.\ MSE & Val.\ MSE & sd & Val.\ $R^2$ & Note\\",
             r"\midrule\endfirsthead",
             r"\toprule", r"\# & Model & Space & Param & Value & Tr.\ MSE & Val.\ MSE & sd & Val.\ $R^2$ & Note\\",
             r"\midrule\endhead", r"\bottomrule\endfoot"]
    prev = None
    for i, row in r.iterrows():
        fam = row.family
        if prev is not None and fam != prev:
            lines.append(r"\midrule")
        prev = fam
        is_best = (not pd.isna(best.get(i, np.nan))) and np.isclose(row.val_mse, best[i])
        val = f"{row.val_mse:.4f}"
        if is_best:
            val = r"\textbf{" + val + "}"
        note = {"diagnostic": "diag", "extension": "ext"}.get(row.note, "") if not pd.isna(row.note) else ""
        lines.append(" & ".join([str(i + 1), tex(row.model), tex(row.space), tex(row.param), fmt_value(row.value),
                                 f"{row.train_mse:.4f}", val, f"{row.val_mse_std:.4f}", f"{row.val_r2:.3f}",
                                 note]) + r"\\")
    lines.append(r"\end{longtable}")
    (OUT / "cv_results_full.tex").write_text("\n".join(lines) + "\n")
    log.info("wrote %s", OUT / "cv_results_full.tex")


def fold_table() -> None:
    o = pd.read_csv(RES / "oof_predictions.csv", index_col=0, parse_dates=True).dropna()
    cols = [("har_ols", "HAR-OLS"), ("linear_selected", "LAD (linear)"), ("tree_selected", "Random forest"),
            ("knn_selected", "KNN")]
    lines = [r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
             r"Fold & Validation block & $n$ & sd$(y)$ & " + " & ".join(c[1] for c in cols) + r"\\", r"\midrule"]
    for k, (a, b) in enumerate(FOLDS, 1):
        s = o.loc[a:b]
        mses = [np.mean((s.y - s[c]) ** 2) for c, _ in cols]
        lines.append(f"{k} & {a} -- {b} & {len(s)} & {s.y.std():.3f} & " + " & ".join(f"{m:.4f}" for m in mses) + r"\\")
        log.info("fold %d %s..%s n=%d mse=%s", k, a, b, len(s), np.round(mses, 4))
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "fold_mse.tex").write_text("\n".join(lines) + "\n")
    log.info("wrote %s", OUT / "fold_mse.tex")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    full_table()
    fold_table()
