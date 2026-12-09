"""Deeper diagnostics of the final FreightGAMModel and of all discovered data patterns.

Usage:  python scripts/diagnostics.py      -> reports/diagnostics.md

A  segment errors on the Sep-Oct holdout (equipment, distance, weight, market, month, region, imputed, seen/unseen lane)
B  calibration by predicted price decile
C  daily residual whiteness, autocorrelation, and holiday checks
D  quote_signal monthly leakage audit (train vs validation)
E  lane variance decomposition (within-lane noise vs directed lane random effect, A->B vs B->A, stability over time & equipment)
F  quarter-end surge consistency across Q1, Q2, Q3 and equipment types
G  outlier threshold sensitivity
H  monotonicity & out-of-hull extrapolation check (Laredo)
I  noise floor vs time-based CV
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freight import config  # noqa: E402
from freight.data import clean, daily_market_index, load_csv, log_rpm_target, weight_medians  # noqa: E402
from freight.model import FreightGAMModel, flag_outliers  # noqa: E402
from freight.validation import metrics, time_folds  # noqa: E402

OUT: list[str] = []


def say(text: str = "") -> None:
    print(text, flush=True)
    OUT.append(text)


def table(df: pd.DataFrame) -> None:
    say(df.to_markdown())
    say()


def seg(frame: pd.DataFrame, by) -> pd.DataFrame:
    g = frame.groupby(by, observed=True)
    return pd.DataFrame({
        "rows": g.size(),
        "MAPE_%": g.ape.mean().mul(100).round(2),
        "MAE_$": g.ae.mean().round(2),
        "bias_%": g.apply(lambda d: 100 * (d.pred.sum() / d.y.sum() - 1), include_groups=False).round(2),
    })


def fold3():
    raw = load_csv(config.TRAIN_PATH)
    _, tr_m, te_m = list(time_folds(raw["date"]))[-1]
    med = weight_medians(raw[tr_m])
    tr_all = clean(raw[tr_m], med)
    te_all = clean(raw[te_m], med)
    mi_f3 = daily_market_index(tr_all, te_all)
    tr = tr_all[~flag_outliers(tr_all)].copy()
    te_ok = ~flag_outliers(clean(raw, med))[te_m]
    te = te_all[te_ok].copy()
    return raw, med, tr, te, mi_f3


def main() -> None:
    raw, med, tr, te, mi_f3 = fold3()
    val_raw = load_csv(config.VALIDATION_PATH)
    val = clean(val_raw, weight_medians(raw))
    say("# Diagnostics (FreightGAMModel)\n")
    say(f"Fold 3: train Jan-Aug ({len(tr):,} clean rows), test Sep-Oct ({len(te):,} clean rows).\n")

    model = FreightGAMModel().fit(tr, daily_mi=mi_f3)
    te["pred"] = model.predict(te, daily_mi=mi_f3)
    te["y"] = te[config.TARGET]
    te["ae"] = (te.pred - te.y).abs()
    te["ape"] = te.ae / te.y
    m3 = metrics(te.y, te.pred)
    say(
        f"Overall Fold 3: MAPE {m3['MAPE_%']:.3f}%  MAE ${m3['MAE']:.2f}  "
        f"RMSE ${m3['RMSE']:.2f}  bias {m3['bias_%']:+.2f}%  "
        f"(trend {model.annual_trend_pct:+.2f}%/yr, EB lambda={model.eb_lambda_:.2f})\n"
    )

    # ---------------------------------------------------------------- A
    say("## A. Segment errors (Sep-Oct holdout)\n")
    seen_lanes = set(tr.pickup + "->" + tr.delivery)
    te["distance_band"] = pd.cut(te.distance, [0, 200, 500, 1000, 1500, 2000, 4000])
    te["weight_band"] = pd.cut(te.weight, [0, 15000, 25000, 35000, 45000, 48000])
    te["market_band"] = pd.qcut(te.market_index, 4)
    te["month"] = te.date.dt.month
    te["pickup_region"] = pd.cut(
        te.pickup_lon, [-130, -105, -95, -85, -60], labels=["West", "Mountain/TX", "Central", "East"]
    )
    te["imputed"] = np.where(
        te.weight_missing.eq(1) | te.market_index_missing.eq(1),
        "weight/mi imputed",
        np.where(te.weight_negative.eq(1), "weight sign fixed", "original"),
    )
    te["lane_seen"] = np.where((te.pickup + "->" + te.delivery).isin(seen_lanes), "seen lane", "unseen lane")
    for by in [
        "equipment",
        "distance_band",
        "weight_band",
        "market_band",
        "month",
        "pickup_region",
        "imputed",
        "lane_seen",
    ]:
        say(f"**{by}**\n")
        table(seg(te, by))

    # ---------------------------------------------------------------- B
    say("## B. Calibration by predicted price decile\n")
    te["pred_decile"] = pd.qcut(te.pred, 10)
    table(seg(te, "pred_decile"))

    # ---------------------------------------------------------------- C
    say("## C. Daily residual whiteness and holiday checks (full data, 5-fold OOF)\n")
    full = clean(raw, weight_medians(raw))
    full = full[~flag_outliers(full)].copy().reset_index(drop=True)
    mi_all = daily_market_index(full, val)
    oof = np.empty(len(full))
    for a, b in KFold(5, shuffle=True, random_state=42).split(full):
        m = FreightGAMModel().fit(full.iloc[a], daily_mi=mi_all)
        oof[b] = np.log(m.predict(full.iloc[b], daily_mi=mi_all))
    full["res"] = np.log(full[config.TARGET].to_numpy()) - oof
    daily = full.groupby("date").res.mean()
    expected_daily_std = full.res.std() / np.sqrt(full.groupby("date").size().mean())
    say(
        f"Std of daily mean residual: {100*daily.std():.3f}% "
        f"(expected if loads were independent: {100*expected_daily_std:.3f}%; per-load OOF std {100*full.res.std():.3f}%). "
        f"Lag-1 autocorrelation: {daily.autocorr(1):+.2f}.\n"
    )
    hol = {
        "New Year 01-01": "2025-01-01",
        "MLK 01-20": "2025-01-20",
        "Presidents 02-17": "2025-02-17",
        "Memorial 05-26": "2025-05-26",
        "Juneteenth 06-19": "2025-06-19",
        "July 4": "2025-07-04",
        "Labor Day 09-01": "2025-09-01",
        "Columbus 10-13": "2025-10-13",
    }
    rows = []
    for name, d_str in hol.items():
        d = pd.Timestamp(d_str)
        win = daily[(daily.index >= d - pd.Timedelta(days=3)) & (daily.index <= d + pd.Timedelta(days=3))]
        rows.append({
            "holiday": name,
            "day_%": round(100 * daily.get(d, np.nan), 3),
            "+-3 days_%": round(100 * win.mean(), 3),
        })
    table(pd.DataFrame(rows).set_index("holiday"))
    z = daily / (full.res.std() / np.sqrt(full.groupby("date").size()))
    say(f"Days with |z| > 3: {int((z.abs() > 3).sum())} of {len(z)}.\n")

    # ---------------------------------------------------------------- D
    say("## D. quote_signal target-leakage audit (monthly)\n")
    full["rpm"] = full[config.TARGET] / full["distance"]
    qrows = []
    for m_num in range(1, 11):
        g = full[full.date.dt.month == m_num]
        sl, ic = np.polyfit(g["rpm"], g["quote_signal"], 1)
        qrows.append({
            "month": f"2025-{m_num:02d} (train)",
            "corr(qs, rpm)": round(float(g["quote_signal"].corr(g["rpm"])), 4),
            "slope_on_rpm": round(float(sl), 3),
            "corr(qs, log_dist)": round(float(g["quote_signal"].corr(np.log(g["distance"]))), 4),
            "qs_std": round(float(g["quote_signal"].std()), 4),
        })
    for m_num in (11, 12):
        g = val[val.date.dt.month == m_num]
        qrows.append({
            "month": f"2025-{m_num:02d} (val)",
            "corr(qs, rpm)": np.nan,
            "slope_on_rpm": np.nan,
            "corr(qs, log_dist)": round(float(g["quote_signal"].corr(np.log(g["distance"]))), 4),
            "qs_std": round(float(g["quote_signal"].std()), 4),
        })
    table(pd.DataFrame(qrows).set_index("month"))

    # ---------------------------------------------------------------- E
    say("## E. Directed lane random effect & variance decomposition\n")
    m_nolane = FreightGAMModel(use_lane_eb=False).fit(full, daily_mi=mi_all)
    full["r_nolane"] = log_rpm_target(full) - np.log(
        m_nolane.predict(full, daily_mi=mi_all) / full["distance"].to_numpy()
    )
    full["lane"] = full.pickup + "->" + full.delivery
    m_full = FreightGAMModel().fit(full, daily_mi=mi_all)
    g_lane = full.groupby("lane")["r_nolane"].agg(["size", "mean"])
    g_lane["rev"] = [f"{b}->{a}" for a, b in (l.split("->") for l in g_lane.index)]
    g_lane["rev_mean"] = g_lane["rev"].map(g_lane["mean"])
    g_lane["rev_n"] = g_lane["rev"].map(g_lane["size"])
    both = g_lane[(g_lane["size"] >= 10) & (g_lane["rev_n"] >= 10)]

    h1 = full[full.date.dt.month <= 5].groupby("lane")["r_nolane"].agg(["size", "mean"])
    h2 = full[full.date.dt.month >= 6].groupby("lane")["r_nolane"].agg(["size", "mean"])
    mh = h1.join(h2, lsuffix="_1", rsuffix="_2").dropna()
    mh = mh[(mh.size_1 >= 6) & (mh.size_2 >= 6)]

    dv = full[full.equipment == "Dry Van"].groupby("lane")["r_nolane"].agg(["size", "mean"])
    ot = full[full.equipment != "Dry Van"].groupby("lane")["r_nolane"].agg(["size", "mean"])
    me = dv.join(ot, lsuffix="_dv", rsuffix="_ot").dropna()
    me = me[(me.size_dv >= 6) & (me.size_ot >= 6)]

    say(
        f"- Within-lane load noise sigma_eps: **{100*m_full.sigma_eps_:.3f}%** "
        f"(MAPE floor if this noise is Gaussian: **{100*m_full.sigma_eps_*np.sqrt(2/np.pi):.3f}%**)\n"
        f"- Directed lane random effect sigma_lane: **{100*m_full.sigma_lane_:.3f}%** "
        f"(Empirical Bayes shrinkage lambda = {m_full.eb_lambda_:.2f})\n"
        f"- Reverse-direction correlation corr(A->B, B->A) (n>=10, {len(both)} lanes): "
        f"**{both['mean'].corr(both['rev_mean']):+.3f}** (directed effects are independent)\n"
        f"- Temporal stability corr(Jan-May, Jun-Oct) ({len(mh)} lanes): **{mh['mean_1'].corr(mh['mean_2']):+.3f}**\n"
        f"- Cross-equipment stability corr(Dry Van, Flatbed/Reefer) ({len(me)} lanes): "
        f"**{me['mean_dv'].corr(me['mean_ot']):+.3f}**\n"
    )

    # ---------------------------------------------------------------- F
    say("## F. Quarter-end surge consistency across Q1, Q2, Q3\n")
    m_no_qe = FreightGAMModel(use_qe=False, use_lane_eb=False).fit(
        full[(full.date + pd.offsets.QuarterEnd(0) - full.date).dt.days >= 45], daily_mi=mi_all
    )
    full["qe_excess_%"] = 100.0 * np.log(full[config.TARGET] / m_no_qe.predict(full, daily_mi=mi_all))
    full["d2qe"] = (full.date + pd.offsets.QuarterEnd(0) - full.date).dt.days
    full["quarter"] = "Q" + full.date.dt.quarter.astype(str)
    late_qe = full[full["d2qe"] <= 6]
    piv_q = late_qe.pivot_table(index="equipment", columns="quarter", values="qe_excess_%", aggfunc="mean").round(2)
    piv_q["Model Peak (d=0)"] = pd.Series(m_full.qe_peak_pct()).round(2)
    table(piv_q)

    # ---------------------------------------------------------------- G
    say("## G. Outlier threshold sensitivity\n")
    c = clean(raw, weight_medians(raw))
    rows = [{"factor": f, "flagged": int(flag_outliers(c, factor=f).sum())} for f in (1.3, 1.5, 1.8, 2.0)]
    table(pd.DataFrame(rows).set_index("factor"))

    # ---------------------------------------------------------------- H
    say("## H. Monotonicity and out-of-hull extrapolation (Laredo)\n")
    mono_rows = []
    for eq in config.EQUIPMENT_TYPES:
        row = full[full.equipment == eq].iloc[[0]].copy()
        for col, vals in (
            ("market_index", np.linspace(0.65, 1.5, 40)),
            ("weight", np.linspace(5_000, 47_500, 40)),
            ("distance", np.linspace(70, 3_500, 40)),
        ):
            g = pd.concat([row] * len(vals), ignore_index=True)
            g[col] = vals
            p = m_full.predict(g, daily_mi=mi_all)
            mono_rows.append({
                "equipment": eq,
                "feature": col,
                "strictly_increasing": bool(np.all(np.diff(p) > 0)),
                "min_step_$": round(float(np.diff(p).min()), 4),
            })
    table(pd.DataFrame(mono_rows))
    val_preds = m_full.predict(val, daily_mi=mi_all)
    lar_mask = (val.pickup.eq("Laredo") | val.delivery.eq("Laredo")).to_numpy()
    say(
        f"Laredo validation loads (n={int(lar_mask.sum())}, lat=25.50 outside train lat min 28.36): "
        f"predicted RPM median ${np.median(val_preds[lar_mask] / val.distance.to_numpy()[lar_mask]):.2f}/mi "
        f"vs overall validation median ${np.median(val_preds / val.distance.to_numpy()):.2f}/mi.\n"
    )

    # ---------------------------------------------------------------- I
    say("## I. Noise floor vs time-based CV\n")
    ape_oof = np.abs(np.exp(oof) - full[config.TARGET].to_numpy()) / full[config.TARGET].to_numpy()
    say(
        f"- Estimated noise floor for known lanes (Gaussian noise, sigma_eps={100*m_full.sigma_eps_:.2f}%): "
        f"**{100*m_full.sigma_eps_*np.sqrt(2/np.pi):.3f}% MAPE**\n"
        f"- Random 5-fold OOF (same days in train & test): **{100*ape_oof.mean():.3f}% MAPE**\n"
        f"- Strict time-based Fold 3 (Sep-Oct holdout): **{m3['MAPE_%']:.3f}% MAPE**\n"
    )

    config.REPORT_DIR.mkdir(exist_ok=True)
    (config.REPORT_DIR / "diagnostics.md").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
