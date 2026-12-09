"""Unit tests for cleaning, features, splits, causal regime detection, and models.

Run:  python -m pytest -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from freight import config  # noqa: E402
from freight.data import clean, daily_market, daily_market_index, december_inputs, weight_medians  # noqa: E402
from freight.features import (  # noqa: E402
    FEATURES,
    build_features,
    days_to_quarter_end,
    extract_causal_mi_shock,
    fit_weekly_mi_cycle,
    great_circle_miles,
)
from freight.model import FreightGAMModel, LGBMRateModel, flag_outliers  # noqa: E402
from freight.validation import metrics, time_folds  # noqa: E402


def make_loads(
    n=1200,
    seed=0,
    start="2025-01-01",
    days=300,
    with_qe=False,
    with_regime_jump=False,
    with_lane_effect=False,
):
    rng = np.random.default_rng(seed)
    cities = {
        "A": (35.0, -90.0),
        "B": (40.0, -80.0),
        "C": (30.0, -100.0),
        "D": (42.0, -88.0),
        "E": (33.0, -112.0),
        "F": (38.0, -76.0),
    }
    names = list(cities)
    p = rng.choice(names, n)
    d = np.array([rng.choice([c for c in names if c != x]) for x in p])
    date = pd.Timestamp(start) + pd.to_timedelta(rng.integers(0, days, n), unit="D")
    eq = rng.choice(config.EQUIPMENT_TYPES, n)
    wt = rng.uniform(10_000, 45_000, n)
    df = pd.DataFrame({
        "load_id": [f"TR-{i:06d}" for i in range(n)],
        "pickup": p,
        "delivery": d,
        "pickup_lat": [cities[c][0] for c in p],
        "pickup_lon": [cities[c][1] for c in p],
        "delivery_lat": [cities[c][0] for c in d],
        "delivery_lon": [cities[c][1] for c in d],
        "equipment": eq,
        "weight": wt,
        "date": date,
        "quote_signal": rng.normal(2.05, 0.22, n),
    })
    df["distance"] = 1.18 * great_circle_miles(df.pickup_lat, df.pickup_lon, df.delivery_lat, df.delivery_lon)
    day = (df["date"] - pd.Timestamp("2025-01-01")).dt.days.to_numpy(dtype=float)
    jump = 0.15 * (day >= 150) if with_regime_jump else 0.0
    df["market_index"] = 1.0 + 0.10 * np.sin(2 * np.pi * day / 7.0) + jump + rng.normal(0, 0.01, n)

    log_rate = (
        np.log(2.0)
        + 0.90 * np.log(df["distance"].to_numpy())
        + 0.12 * (df["market_index"].to_numpy() - 1.0)
        + 0.0002 * day
        + 0.07 / (1.0 + np.exp(-(wt - 30_000.0) / 4_000.0))
        + 0.05 * (eq == "Flatbed")
        + 0.10 * (eq == "Reefer")
    )
    if with_regime_jump:
        log_rate = log_rate + 0.08 * jump
    if with_qe:
        d2qe = days_to_quarter_end(df["date"])
        u = np.clip(1.0 - d2qe / 40.0, 0.0, 1.0) ** 1.8
        amp = np.where(eq == "Flatbed", 0.085, np.where(eq == "Reefer", 0.055, 0.027))
        log_rate = log_rate + amp * u
    if with_lane_effect:
        lane_rng = np.random.default_rng(999)
        lane_map = {f"{a}->{b}": lane_rng.normal(0, 0.03) for a in names for b in names if a != b}
        lanes = df["pickup"] + "->" + df["delivery"]
        log_rate = log_rate + lanes.map(lane_map).to_numpy()
    df["posted_rate"] = np.exp(log_rate + rng.normal(0, 0.015, n))
    return df


# ---------------------------------------------------------------- cleaning
def test_negative_weight_is_made_positive():
    df = make_loads(50)
    df.loc[0, "weight"] = -30_000
    out = clean(df, weight_medians(df))
    assert out.loc[0, "weight"] == 30_000
    assert out.loc[0, "weight_negative"] == 1
    assert (out["weight"] > 0).all()


def test_missing_weight_uses_training_median_per_equipment():
    train = make_loads(200)
    val = make_loads(20, seed=1)
    val.loc[3, "weight"] = np.nan
    med = weight_medians(train)
    out = clean(val, med)
    assert out.loc[3, "weight"] == pytest.approx(med[val.loc[3, "equipment"]])
    assert out.loc[3, "weight_missing"] == 1


def test_weight_clipped_to_valid_range():
    df = make_loads(10)
    df.loc[0, "weight"] = 90_000
    out = clean(df, weight_medians(df))
    assert out.loc[0, "weight"] == config.WEIGHT_MAX


def test_missing_market_index_filled_from_same_day():
    df = make_loads(10)
    df["date"] = pd.Timestamp("2025-03-01")
    df["market_index"] = 1.2
    df.loc[4, "market_index"] = np.nan
    out = clean(df, weight_medians(df))
    assert out.loc[4, "market_index"] == pytest.approx(1.2)
    assert out.loc[4, "market_index_missing"] == 1


def test_clean_does_not_mutate_input():
    df = make_loads(20)
    df.loc[0, "weight"] = -1
    before = df.copy()
    clean(df, weight_medians(df))
    pd.testing.assert_frame_equal(df, before)


def test_unknown_equipment_rejected():
    df = make_loads(5)
    df.loc[0, "equipment"] = "Tanker"
    with pytest.raises(ValueError):
        clean(df, weight_medians(df.iloc[1:]))


# ---------------------------------------------------------------- features
def test_feature_matrix_excludes_city_names_month_and_leaky_quote_signal():
    x = build_features(clean(make_loads(30), None))
    assert list(x.columns) == FEATURES
    assert not {"pickup", "delivery", "month", "date", "quote_signal"} & set(x.columns)


def test_features_have_no_nans():
    df = make_loads(100)
    df.loc[:10, "weight"] = np.nan
    x = build_features(clean(df, weight_medians(df)))
    assert not x.drop(columns="equipment").isna().any().any()


def test_great_circle_known_distance():
    assert great_circle_miles(40.7128, -74.0060, 34.0522, -118.2437) == pytest.approx(2446, rel=0.01)


def test_unseen_city_still_gets_features():
    train = make_loads(100)
    new = make_loads(5, seed=3)
    new["pickup"] = "NeverSeen"
    x = build_features(clean(new, weight_medians(train)))
    assert not x.drop(columns="equipment").isna().any().any()


def test_days_to_quarter_end_exact():
    dates = pd.Series(pd.to_datetime(["2025-03-31", "2025-04-01", "2025-06-30", "2025-12-01", "2025-12-31"]))
    assert days_to_quarter_end(dates).tolist() == [0.0, 90.0, 0.0, 30.0, 0.0]


def test_causal_mi_shock_detects_step_without_lookahead():
    dates = pd.date_range("2025-01-01", "2025-12-31", freq="D")
    t = np.arange(len(dates), dtype=float)
    mi = pd.Series(
        1.0 + 0.15 * np.sin(2 * np.pi * t / 365.0) + 0.10 * np.sin(2 * np.pi * t / 7.0)
        + 0.12 * (t >= 100) - 0.16 * (t >= 210),
        index=dates,
    )
    w_coef = fit_weekly_mi_cycle(mi.loc[:"2025-06-30"])
    shock_full = extract_causal_mi_shock(mi, w_coef)
    shock_early = extract_causal_mi_shock(mi.loc[:"2025-06-30"], w_coef)
    # Causal: values on Jan-Jun must be identical whether Jul-Dec is present or not
    np.testing.assert_allclose(shock_full.loc[:"2025-06-30"].to_numpy(), shock_early.to_numpy(), atol=1e-12)
    # Exact jump detection
    assert shock_full.loc["2025-04-10"] == pytest.approx(0.0, abs=1e-6)
    assert shock_full.loc["2025-04-11"] == pytest.approx(0.12, abs=0.01)
    assert shock_full.loc["2025-12-31"] == pytest.approx(-0.04, abs=0.015)


# ---------------------------------------------------------------- splits
def test_time_folds_never_train_on_future():
    dates = pd.Series(pd.date_range("2025-01-01", "2025-10-31", freq="D"))
    folds = list(time_folds(dates))
    assert len(folds) == 3
    for _, tr, te in folds:
        assert dates[tr].max() < dates[te].min()
        assert not (tr & te).any()
    _, tr, te = folds[-1]
    assert dates[te].dt.month.unique().tolist() == [9, 10]


def test_metrics_perfect_prediction():
    m = metrics([100, 200], [100, 200])
    assert m["MAE"] == 0 and m["MAPE_%"] == 0 and m["bias_%"] == 0


# ---------------------------------------------------------------- models
def test_outlier_flagging_finds_injected_errors():
    df = clean(make_loads(1500, days=300), None)
    bad = np.arange(0, 1500, 100)
    df.loc[bad[::2], config.TARGET] *= 4
    df.loc[bad[1::2], config.TARGET] *= 0.25
    flags = flag_outliers(df)
    assert flags[bad].all()
    assert flags.sum() <= len(bad) + 5


def test_gam_recovers_trend_and_extrapolates():
    train = clean(make_loads(2000, days=300), None)
    future = clean(make_loads(400, seed=9, start="2025-11-01", days=60), None)
    mi = daily_market_index(train, future)
    m = FreightGAMModel().fit(train, daily_mi=mi)
    assert m.slope == pytest.approx(0.0002, rel=0.15)
    no_trend = FreightGAMModel(use_trend=False).fit(train, daily_mi=mi)
    y = future[config.TARGET].to_numpy()
    bias_trend = abs(np.mean(m.predict(future, daily_mi=mi) / y - 1))
    bias_flat = abs(np.mean(no_trend.predict(future, daily_mi=mi) / y - 1))
    assert bias_trend < bias_flat


def test_gam_learns_equipment_quarter_end_surge_and_transfers_to_december():
    train = clean(make_loads(4000, days=304, with_qe=True), None)
    future = clean(make_loads(800, seed=7, start="2025-11-01", days=61, with_qe=True), None)
    mi = daily_market_index(train, future)
    m_qe = FreightGAMModel(use_qe=True).fit(train, daily_mi=mi)
    m_no_qe = FreightGAMModel(use_qe=False).fit(train, daily_mi=mi)
    peaks = m_qe.qe_peak_pct()
    assert peaks["Flatbed"] > peaks["Reefer"] > peaks["Dry Van"] > 1.5
    mape_qe = metrics(future[config.TARGET], m_qe.predict(future, daily_mi=mi))["MAPE_%"]
    mape_no = metrics(future[config.TARGET], m_no_qe.predict(future, daily_mi=mi))["MAPE_%"]
    assert mape_qe < mape_no - 0.5


def test_gam_ignores_corrupted_quote_signal():
    train = clean(make_loads(1500, days=300), None)
    future = clean(make_loads(200, seed=5, start="2025-11-01", days=60), None)
    mi = daily_market_index(train, future)
    m = FreightGAMModel().fit(train, daily_mi=mi)
    p1 = m.predict(future, daily_mi=mi)
    future_corrupt = future.copy()
    future_corrupt["quote_signal"] = 999.0
    p2 = m.predict(future_corrupt, daily_mi=mi)
    np.testing.assert_allclose(p1, p2, rtol=0, atol=0)


def test_gam_eb_lane_improves_seen_lanes_and_handles_unseen_cities_safely():
    train = clean(make_loads(3000, days=280, with_lane_effect=True), None)
    seen_test = clean(make_loads(600, seed=2, start="2025-11-01", days=60, with_lane_effect=True), None)
    mi = daily_market_index(train, seen_test)
    m_eb = FreightGAMModel(use_lane_eb=True).fit(train, daily_mi=mi)
    m_no = FreightGAMModel(use_lane_eb=False).fit(train, daily_mi=mi)
    assert metrics(seen_test[config.TARGET], m_eb.predict(seen_test, daily_mi=mi))["MAPE_%"] < (
        metrics(seen_test[config.TARGET], m_no.predict(seen_test, daily_mi=mi))["MAPE_%"]
    )
    # Unseen out-of-hull city (like Laredo at lat=25.5) yields finite positive predictions
    unseen = seen_test.iloc[:5].copy()
    unseen["pickup"] = "Laredo"
    unseen["pickup_lat"] = 25.5
    unseen["pickup_lon"] = -97.2
    p = m_eb.predict(unseen, daily_mi=mi)
    assert np.isfinite(p).all() and (p > 0).all()


def test_gam_monotone_in_market_index_weight_and_distance():
    train = clean(make_loads(2500, days=300), None)
    m = FreightGAMModel().fit(train)
    row = train.iloc[[0]].copy()
    for col, values in (
        ("market_index", np.linspace(0.7, 1.4, 20)),
        ("weight", np.linspace(5_000, 47_500, 20)),
        ("distance", np.linspace(100, 3_000, 20)),
    ):
        grid = pd.concat([row] * len(values), ignore_index=True)
        grid[col] = values
        assert np.all(np.diff(m.predict(grid)) > 0), col


def test_lgbm_benchmark_predictions_positive_and_finite():
    train = clean(make_loads(500), None)
    p = LGBMRateModel(n_estimators=100).fit(train).predict(train)
    assert np.isfinite(p).all() and (p > 0).all()


# ---------------------------------------------------------------- december
def test_december_inputs_get_market_from_validation_days(tmp_path):
    dec = pd.DataFrame({
        "pickup": "Lexington",
        "delivery": "Fort Wayne",
        "distance": 360,
        "equipment": "Dry Van",
        "weight": 32000,
        "date": pd.date_range("2025-12-01", periods=3).strftime("%Y-%m-%d"),
        "predicted_rate": np.nan,
    })
    path = tmp_path / "dec.csv"
    dec.to_csv(path, index=False)
    val = pd.DataFrame({
        "date": pd.to_datetime(["2025-12-01", "2025-12-01", "2025-12-02", "2025-12-03"]),
        "market_index": [0.8, 1.0, 1.1, 1.2],
        "quote_signal": [2, 2, 2, 2],
    })
    out = december_inputs(path, daily_market(val))
    assert out["market_index"].tolist() == pytest.approx([0.9, 1.1, 1.2])
