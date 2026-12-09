"""Feature engineering and causal market-regime extraction.

Key design choices driven by forensic EDA:

* ``quote_signal`` is excluded from default ``FEATURES`` because it is a
  target-leakage trap (+rpm / 4.15-rpm / noise across training months, and pure
  uncorrelated noise in validation). It remains accessible via ``columns=...``
  strictly for ablation diagnostics.
* No city-name features in the base feature matrix: ``validation.csv`` contains
  8 cities never seen in training (including Laredo at lat=25.5, south of the
  training latitude hull). Smooth bounded Fourier spatial terms in (lat, lon)
  generalize cleanly to unseen cities and extrapolate safely outside the hull;
  persistent directed lane effects (for the 87.8% of validation loads on seen
  lanes) are handled separately via Empirical Bayes shrinkage in ``model.py``.
* Quarter-end timing (``days_to_quarter_end``): rates ramp smoothly over the
  final ~40 days of every quarter (Mar, Jun, Sep -> Dec), with equipment-
  specific amplitudes (~+2.7% Dry Van, +5.5% Reefer, +8.5% Flatbed at quarter
  end). Because this depends only on calendar position within the quarter, it
  transfers cleanly from Q1–Q3 to Q4 (Nov–Dec).
* Causal ``market_index`` regime-step detector (``extract_causal_mi_shock``):
  daily ``market_index`` combines a smooth annual/weekly cycle with sharp
  single-day regime jumps (Apr 16, Jul 25, Oct 3) where rates shift by ~0.20
  log points per unit jump rather than the baseline ~0.12 slope. Removing the
  7-day cycle (fit strictly on training dates) and causally accumulating jumps
  above threshold tracks regime level into future test/validation periods
  without labels or lookahead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

EARTH_RADIUS_MILES = 3958.8
TREND_REFERENCE_DATE = pd.Timestamp("2025-01-01")
QE_WINDOW_DAYS = 40.0
MI_JUMP_THRESHOLD = 0.04

FEATURES = [
    "log_distance",
    "great_circle",
    "circuity",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "delta_lat",
    "delta_lon",
    "bearing_sin",
    "bearing_cos",
    "equipment",
    "weight",
    "weight_missing",
    "market_index",
]
CATEGORICAL = ["equipment"]


def great_circle_miles(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return np.asarray(2 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0))), dtype=float)


def days_since_reference(dates: pd.Series) -> np.ndarray:
    return (pd.to_datetime(dates) - TREND_REFERENCE_DATE).dt.days.to_numpy(dtype=float)


def days_to_quarter_end(dates: pd.Series) -> np.ndarray:
    d = pd.to_datetime(dates)
    q_end = d + pd.offsets.QuarterEnd(0)
    return (q_end - d).dt.days.to_numpy(dtype=float)


def quarter_end_basis(dates: pd.Series, window_days: float = QE_WINDOW_DAYS) -> np.ndarray:
    """Smooth ramp basis on the final ``window_days`` of each calendar quarter.
    Zero more than ``window_days`` before quarter end, smoothly accelerating to
    its peak on Mar 31, Jun 30, Sep 30, and Dec 31."""
    d2qe = days_to_quarter_end(dates)
    u = np.clip(1.0 - d2qe / window_days, 0.0, 1.0)
    return np.column_stack([u, u**2, u**3])


def fourier_geo_basis(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Bounded, smooth separable spatial basis in (lat, lon). Uses 2 harmonics
    spanning the continental US plus standardized linear terms, avoiding
    high-degree polynomial divergence on out-of-hull cities such as Laredo."""
    la = np.asarray(lat, dtype=float)
    lo = np.asarray(lon, dtype=float)
    return np.column_stack([
        (la - 35.0) / 10.0,
        (lo + 90.0) / 20.0,
        np.sin(2 * np.pi * la / 28.0),
        np.cos(2 * np.pi * la / 28.0),
        np.sin(2 * np.pi * la / 14.0),
        np.cos(2 * np.pi * la / 14.0),
        np.sin(2 * np.pi * lo / 42.0),
        np.cos(2 * np.pi * lo / 42.0),
        np.sin(2 * np.pi * lo / 21.0),
        np.cos(2 * np.pi * lo / 21.0),
    ])


def fit_weekly_mi_cycle(daily_mi_train: pd.Series) -> np.ndarray:
    """Fit the 7-day harmonic of daily mean ``market_index`` strictly on
    training dates."""
    s = daily_mi_train.sort_index()
    if len(s) < 14:
        return np.zeros(2, dtype=float)
    r7 = s.rolling(7, center=True).mean()
    wdev = (s - r7).dropna()
    if len(wdev) < 7:
        return np.zeros(2, dtype=float)
    wt = (wdev.index - TREND_REFERENCE_DATE).days.to_numpy(dtype=float)
    xw = np.column_stack([np.sin(2 * np.pi * wt / 7.0), np.cos(2 * np.pi * wt / 7.0)])
    bw, *_ = np.linalg.lstsq(xw, wdev.to_numpy(dtype=float), rcond=None)
    return bw.astype(float)


def extract_causal_mi_shock(
    daily_mi: pd.Series,
    weekly_coef: np.ndarray | None = None,
    train_end_date: pd.Timestamp | None = None,
    jump_thresh: float = MI_JUMP_THRESHOLD,
) -> pd.Series:
    """Strictly causal regime-step extractor on daily mean ``market_index``.

    Removes the 7-day cycle (estimated strictly on training dates), estimates the
    smooth local daily slope from trailing 7-day median differences, and
    accumulates abrupt single-day jumps exceeding ``jump_thresh``. Uses no
    labels and no lookahead beyond each date ``t``.
    """
    s = daily_mi.sort_index().astype(float)
    if len(s) == 0:
        return pd.Series(dtype=float)
    if weekly_coef is None:
        s_tr = s.loc[:train_end_date] if train_end_date is not None else s
        weekly_coef = fit_weekly_mi_cycle(s_tr)
    t = (s.index - TREND_REFERENCE_DATE).days.to_numpy(dtype=float)
    mi_deseas = s - (weekly_coef[0] * np.sin(2 * np.pi * t / 7.0) + weekly_coef[1] * np.cos(2 * np.pi * t / 7.0))
    diffs = mi_deseas.diff().fillna(0.0)
    day_gaps = pd.Series(s.index, index=s.index).diff().dt.days.fillna(1)
    local_slope = diffs.shift(1).rolling(7, min_periods=1).median().fillna(0.0)
    adj_diff = diffs - local_slope
    jumps = np.where((day_gaps == 1) & (np.abs(adj_diff) > jump_thresh), adj_diff, 0.0)
    return pd.Series(np.cumsum(jumps), index=s.index)


def build_features(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Expects a frame that went through ``data.clean``. Returns ``FEATURES``
    unless other ``columns`` are asked for."""
    x = pd.DataFrame(index=df.index)
    x["log_distance"] = np.log(df["distance"])
    gc = great_circle_miles(df["pickup_lat"], df["pickup_lon"], df["delivery_lat"], df["delivery_lon"])
    x["great_circle"] = gc
    # Road miles / straight-line miles. Typically ~1.18; a few city pairs have
    # broken coordinates (e.g. New Orleans-Shreveport ~9.6), so clip.
    x["circuity"] = np.clip(df["distance"].to_numpy(dtype=float) / np.maximum(gc, 1.0), 1.0, 3.0)
    for col in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"):
        x[col] = df[col]
    x["delta_lat"] = df["delivery_lat"] - df["pickup_lat"]
    x["delta_lon"] = df["delivery_lon"] - df["pickup_lon"]
    bearing = np.arctan2(x["delta_lat"], x["delta_lon"])
    x["bearing_sin"] = np.sin(bearing)
    x["bearing_cos"] = np.cos(bearing)
    x["equipment"] = pd.Categorical(df["equipment"], categories=config.EQUIPMENT_TYPES)
    x["weight"] = df["weight"]
    x["weight_missing"] = df.get("weight_missing", 0)
    x["market_index"] = df["market_index"]
    if "quote_signal" in df.columns:
        x["quote_signal"] = df["quote_signal"]
    x["day_of_week"] = df["date"].dt.dayofweek
    x["days_to_qend"] = days_to_quarter_end(df["date"])
    columns = list(columns or FEATURES)
    for col in columns:  # extra columns prepared upstream (e.g. mi_shock, market lags)
        if col not in x.columns:
            x[col] = df[col]
    return x[columns]
