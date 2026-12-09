"""Time-based validation.

The validation set (Nov-Dec 2025) lies entirely *after* the training data
(Jan-Oct 2025). A random K-fold split would let the model train on days that
sit between its test days, which leaks the daily market level and
overstates accuracy. We therefore use expanding-window folds with the same
2-month horizon as the real task:

    fold 1: train Jan-Jun  -> test Jul-Aug
    fold 2: train Jan-Jul  -> test Aug-Sep
    fold 3: train Jan-Aug  -> test Sep-Oct   (closest to the real setting)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON_MONTHS = 2


def time_folds(dates: pd.Series, first_test_month: int = 7, last_month: int = 10):
    """Yield (name, train_mask, test_mask) for expanding-window folds."""
    month = dates.dt.month
    for start in range(first_test_month, last_month - HORIZON_MONTHS + 2):
        end = start + HORIZON_MONTHS - 1
        train = (month < start).to_numpy()
        test = ((month >= start) & (month <= end)).to_numpy()
        yield f"train<=M{start - 1:02d} test=M{start:02d}-M{end:02d}", train, test


def metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    ape = np.abs(err) / y_true
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAPE_%": float(100 * np.mean(ape)),
        "MedAPE_%": float(100 * np.median(ape)),
        "bias_%": float(100 * (np.sum(y_pred) / np.sum(y_true) - 1)),
    }
