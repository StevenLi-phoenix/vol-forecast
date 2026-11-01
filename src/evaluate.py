"""Walk-forward CV, metrics and the 72-row results table (to be implemented)."""
import pandas as pd


def run_grid(weekly: pd.DataFrame) -> pd.DataFrame:
    """Fit 3 models x 4 spaces x 6 regularisation values; return train/val MSE and R2 per row."""
    raise NotImplementedError("CV grid is not implemented yet")
