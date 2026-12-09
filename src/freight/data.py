"""Loading and cleaning of the raw load files.

Data-quality issues handled here (all documented in scripts/eda.py):

* ``quote_signal`` is a target-leakage / corrupted-feature trap: in training it
  alternates by month between ``+1 * rate/distance`` (Jan, Feb, Mar, Jun, Sep),
  ``4.15 - rate/distance`` (Apr, May, Jul, Oct), and pure noise (Aug). In
  validation (Nov–Dec) it is pure uncorrelated noise (~N(2.05, 0.22)), and it
  is absent from ``december_chart_inputs.csv``. The production model excludes
  ``quote_signal`` entirely.
* ``weight`` has negative values (~0.6% of rows). Their absolute values follow
  the same distribution as positive weights and their rates are normal -> sign
  error: take ``abs`` and clip to [5,000, 47,500] lb.
* ``weight`` is missing for ~0.6% of rows -> imputed with the training median
  per equipment type, plus a ``weight_missing`` flag.
* ``market_index`` is missing for ~0.8% of rows. It is a daily market level
  (within-day std 0.025 vs across-day std 0.167), so missing values are filled
  with the same-day mean of other loads (available for validation dates too).
* ``posted_rate`` contains 677 (~1.41%) corrupted label outliers that are 2-5x
  too high or 2-6x too low, separated from the core by a wide empty gap. They
  are removed from training via 5-fold out-of-fold residual screening.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config


def load_csv(path: Path) -> pd.DataFrame:
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"{path} not found. Put the provided CSV files in the data/ folder (see README)."
        )
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def daily_market(df: pd.DataFrame) -> pd.DataFrame:
    """Per-date mean market_index (and quote_signal when present)."""
    cols = [c for c in ("market_index", "quote_signal") if c in df.columns]
    return df.groupby("date")[cols].mean()


def daily_market_index(*frames: pd.DataFrame) -> pd.Series:
    """Per-date mean ``market_index`` across one or more feature frames (labels
    are never touched). Used for same-day imputation and causal regime-step
    detection."""
    parts = [f[["date", "market_index"]] for f in frames if len(f)]
    if not parts:
        return pd.Series(dtype=float)
    combined = pd.concat(parts, ignore_index=True)
    return combined.groupby("date")["market_index"].mean().sort_index()


def clean(
    df: pd.DataFrame,
    weight_medians: dict[str, float] | None = None,
    market_by_date: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return a cleaned copy. ``weight_medians`` must come from training data so
    that validation rows are imputed with training statistics only."""
    out = df.copy()
    for col in ("pickup", "delivery", "equipment"):
        out[col] = out[col].astype(str).str.strip()

    unknown = set(out["equipment"]) - set(config.EQUIPMENT_TYPES)
    if unknown:
        raise ValueError(f"unknown equipment types: {sorted(unknown)}")

    # Weight: sign error -> abs, then clip to the valid range and impute.
    out["weight_negative"] = (out["weight"] < 0).astype(int)
    out["weight"] = out["weight"].abs().clip(config.WEIGHT_MIN, config.WEIGHT_MAX)
    out["weight_missing"] = out["weight"].isna().astype(int)
    if weight_medians is None:
        weight_medians = out.groupby("equipment")["weight"].median().to_dict()
    out["weight"] = out["weight"].fillna(out["equipment"].map(weight_medians))

    # Market index: fill from the same-day mean.
    out["market_index_missing"] = out["market_index"].isna().astype(int)
    same_day = out.groupby("date")["market_index"].transform("mean")
    out["market_index"] = out["market_index"].fillna(same_day)
    if market_by_date is not None and out["market_index"].isna().any():
        mi_series = (
            market_by_date["market_index"]
            if isinstance(market_by_date, pd.DataFrame)
            else market_by_date
        )
        out["market_index"] = out["market_index"].fillna(out["date"].map(mi_series))
    if out["market_index"].isna().any():
        raise ValueError("market_index could not be imputed for some dates")
    return out


def weight_medians(train: pd.DataFrame) -> dict[str, float]:
    w = train["weight"].abs().clip(config.WEIGHT_MIN, config.WEIGHT_MAX)
    return w.groupby(train["equipment"].str.strip()).median().to_dict()


def december_inputs(path: Path, market_by_date: pd.DataFrame) -> pd.DataFrame:
    """The December chart file only has pickup, delivery, distance, equipment,
    weight and date. Coordinates come from the city lookup and daily
    ``market_index`` comes from the daily mean of ``validation.csv`` for the
    same date."""
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    missing = set(df["date"]) - set(market_by_date.index)
    if missing:
        raise ValueError(f"no market data for dates: {sorted(missing)[:3]}")
    df["market_index"] = df["date"].map(market_by_date["market_index"])
    if "quote_signal" in market_by_date.columns:
        df["quote_signal"] = df["date"].map(market_by_date["quote_signal"])
    return df


def city_coordinates(*frames: pd.DataFrame) -> pd.DataFrame:
    """City -> (lat, lon). Each city has exactly one coordinate pair in the data."""
    parts = []
    for f in frames:
        parts.append(f[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1))
        parts.append(f[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1))
    coords = pd.concat(parts).drop_duplicates()
    if coords["city"].duplicated().any():
        raise ValueError("a city has more than one coordinate pair")
    return coords.set_index("city")


def add_coordinates(df: pd.DataFrame, coords: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for side in ("pickup", "delivery"):
        unknown = set(out[side]) - set(coords.index)
        if unknown:
            raise ValueError(f"unknown {side} cities: {sorted(unknown)}")
        out[f"{side}_lat"] = out[side].map(coords["lat"])
        out[f"{side}_lon"] = out[side].map(coords["lon"])
    return out


def log_target(df: pd.DataFrame) -> np.ndarray:
    return np.log(df[config.TARGET].to_numpy(dtype=float))


def log_rpm_target(df: pd.DataFrame) -> np.ndarray:
    return np.log(df[config.TARGET].to_numpy(dtype=float) / df["distance"].to_numpy(dtype=float))
