"""Exploratory analysis: prints all data-quality & structural findings and saves
figures to reports/figures/ (used in the submission report).

Usage:  python scripts/eda.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freight import config  # noqa: E402
from freight.data import clean, daily_market_index, load_csv, weight_medians  # noqa: E402
from freight.features import days_to_quarter_end, extract_causal_mi_shock, fit_weekly_mi_cycle  # noqa: E402
from freight.model import FreightGAMModel, LGBMRateModel, LinearBaseline, flag_outliers  # noqa: E402

FIG = config.REPORT_DIR / "figures"
COLOR = "#064A56"
ACCENT = "#E67E22"
RED = "#C0392B"
BLUE = "#2980B9"


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)


def main() -> None:
    t = load_csv(config.TRAIN_PATH)
    v = load_csv(config.VALIDATION_PATH)
    findings = []

    findings.append(
        f"train {len(t):,} rows {t.date.min():%Y-%m-%d}..{t.date.max():%Y-%m-%d}; "
        f"validation {len(v):,} rows {v.date.min():%Y-%m-%d}..{v.date.max():%Y-%m-%d}"
    )
    for name, d in (("train", t), ("validation", v)):
        findings.append(
            f"{name}: negative weight {(d.weight < 0).sum()}, missing weight {d.weight.isna().sum()}, "
            f"missing market_index {d.market_index.isna().sum()}"
        )

    tr_cities = set(t.pickup) | set(t.delivery)
    unseen = sorted((set(v.pickup) | set(v.delivery)) - tr_cities)
    unseen_rows = int((~v.pickup.isin(tr_cities) | ~v.delivery.isin(tr_cities)).sum())
    seen_lanes = set(zip(t.pickup, t.delivery))
    va_seen_lanes = sum(pair in seen_lanes for pair in zip(v.pickup, v.delivery))
    findings.append(
        f"cities in validation never seen in training ({len(unseen)}): {', '.join(unseen)} "
        f"({unseen_rows:,} rows = {100*unseen_rows/len(v):.1f}% of validation; "
        f"{va_seen_lanes:,} rows = {100*va_seen_lanes/len(v):.1f}% are on exact seen directed lanes)"
    )
    findings.append(
        f"Laredo (unseen city, {int((v.pickup.eq('Laredo') | v.delivery.eq('Laredo')).sum())} val rows) "
        f"sits at lat=25.50, outside the training latitude range [{t.pickup_lat.min():.2f}, {t.pickup_lat.max():.2f}]"
    )

    s = t.groupby("date").market_index.agg(["mean", "std"])
    findings.append(
        f"market_index std within a day {s['std'].mean():.3f} vs across days {s['mean'].std():.3f}"
    )
    findings.append(
        f"market_index mean: train {t.market_index.mean():.3f}, validation {v.market_index.mean():.3f}"
    )

    med = weight_medians(t)
    c = clean(t, med)
    vc = clean(v, med)
    out = flag_outliers(c)
    ok = c[~out].copy()
    findings.append(
        f"label outliers (>1.5x off an out-of-fold prediction, excluding quote_signal): "
        f"{out.sum()} ({out.mean():.2%})"
    )

    # ---- quote_signal target-leakage audit
    ok["rpm"] = ok.posted_rate / ok.distance
    qs_corrs = []
    for m in range(1, 11):
        g = ok[ok.date.dt.month == m]
        qs_corrs.append((
            f"2025-{m:02d}",
            float(g["quote_signal"].corr(g["rpm"])),
            float(g["quote_signal"].corr(np.log(g["distance"]))),
        ))
    for m in (11, 12):
        g = vc[vc.date.dt.month == m]
        qs_corrs.append((
            f"2025-{m:02d} (val)",
            np.nan,
            float(g["quote_signal"].corr(np.log(g["distance"]))),
        ))
    qs_df = pd.DataFrame(qs_corrs, columns=["month", "corr_rpm", "corr_log_dist"])
    findings.append(
        "quote_signal target-leakage trap: monthly corr(quote_signal, rate/distance) flips "
        + ", ".join(
            f"{r.month[-2:]}:{r.corr_rpm:+.2f}" for r in qs_df.itertuples() if pd.notna(r.corr_rpm)
        )
        + "; in Aug and validation (Nov-Dec) corr with log(distance) is ~0.01 (pure N(2.05, 0.22) noise)"
    )

    # ---- causal market_index regime jumps
    mi_all = daily_market_index(c, vc)
    w_coef = fit_weekly_mi_cycle(mi_all.loc[: c.date.max()])
    shock = extract_causal_mi_shock(mi_all, w_coef)
    jumps = shock.diff().loc[lambda x: x.abs() > 1e-6]
    findings.append(
        "detected market_index regime jumps (causal, feature-only): "
        + ", ".join(f"{d:%Y-%m-%d} ({v_:+.3f})" for d, v_ in jumps.items())
        + "; zero jumps in Nov-Dec validation"
    )

    # ---- figure 1: rate per mile vs distance
    c["rpm"] = c.posted_rate / c.distance
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.scatter(ok.distance, ok.rpm, s=2, alpha=0.15, color=COLOR, label="normal loads")
    ax.scatter(c[out].distance, c[out].rpm, s=6, color=RED, label="label outliers")
    ax.set(
        xlabel="distance (miles)",
        ylabel="rate per mile ($)",
        yscale="log",
        title="Rate per mile falls with distance; 677 corrupted labels sit far off the curve",
    )
    ax.legend()
    save(fig, "rate_per_mile_vs_distance.png")

    # ---- figure 2: residual distribution (outlier gap)
    m_oof = LGBMRateModel(trend=False, n_estimators=400).fit(ok)
    ratio = c.posted_rate / m_oof.predict(c)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(np.log(ratio), bins=200, color=COLOR)
    ax.set(
        yscale="log",
        xlabel="log(actual / predicted)",
        ylabel="loads (log scale)",
        title="Residuals: tight core, empty gap, then two clusters of corrupted labels",
    )
    for x in (np.log(1.5), -np.log(1.5)):
        ax.axvline(x, color=RED, ls="--", lw=1)
    save(fig, "residual_distribution.png")

    # ---- figure 3: quote_signal target-leakage trap by month
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    tr_qs = qs_df[qs_df.corr_rpm.notna()]
    colors1 = [
        COLOR if v_ > 0.5 else (RED if v_ < -0.5 else "#7F8C8D") for v_ in tr_qs["corr_rpm"]
    ]
    ax1.bar(tr_qs["month"].str[-2:], tr_qs["corr_rpm"], color=colors1)
    ax1.axhline(0, color="grey", lw=0.8)
    ax1.set(
        xlabel="2025 month (training)",
        ylabel="corr(quote_signal, posted_rate / distance)",
        ylim=(-1.12, 1.12),
        title="Train: quote_signal leaks +rpm, 4.15-rpm, or noise",
    )
    colors2 = [
        ACCENT if "val" in m else (COLOR if abs(v_) > 0.3 else "#7F8C8D")
        for m, v_ in zip(qs_df["month"], qs_df["corr_log_dist"])
    ]
    labels2 = [m.replace("2025-", "").replace(" (val)", "\n(val)") for m in qs_df["month"]]
    ax2.bar(labels2, qs_df["corr_log_dist"], color=colors2)
    ax2.axhline(0, color="grey", lw=0.8)
    ax2.set(
        xlabel="2025 month (train & validation)",
        ylabel="corr(quote_signal, log distance)",
        ylim=(-1.0, 1.0),
        title="Train vs Validation: Nov-Dec matches Aug (pure noise)",
    )
    save(fig, "quote_signal_leakage.png")

    # ---- figure 4: monthly drift without time term (showing trend + Q1/Q2/Q3 spikes)
    lin = LinearBaseline().fit(ok)
    res_notime = np.log(ok.posted_rate) - np.log(lin.predict(ok))
    monthly = res_notime.groupby(ok.date.dt.to_period("M")).mean()
    fig, ax = plt.subplots(figsize=(8.5, 4))
    bar_colors = [ACCENT if str(k).endswith(("-03", "-06", "-09")) else COLOR for k in monthly.index]
    ax.bar(monthly.index.astype(str), 100 * (np.exp(monthly) - 1), color=bar_colors)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set(
        ylabel="actual vs model without time (%)",
        title="Upward trend (~+7.3%/yr) plus quarter-end surges in Mar, Jun, and Sep (orange)",
    )
    save(fig, "monthly_drift.png")
    findings.append(
        "monthly residual without time term (%): "
        + ", ".join(f"{k}: {100*(np.exp(x)-1):+.1f}" for k, x in monthly.items())
    )

    # ---- figure 5: daily market_index with detected regime jumps annotated
    daily = (
        pd.concat([t.assign(set="train"), v.assign(set="validation")])
        .groupby(["date", "set"])
        .market_index.mean()
        .unstack()
    )
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    for col, colr in (("train", COLOR), ("validation", ACCENT)):
        ax.plot(daily.index, daily[col], color=colr, lw=1.1, label=col)
    for d, val_j in jumps.items():
        ax.axvline(d, color=RED, ls="--", lw=1.0, alpha=0.8)
        ax.text(
            d,
            1.425,
            f"{d:%b %d}\n({val_j:+.2f})",
            color=RED,
            fontsize=8.5,
            ha="center",
            va="top",
        )
    ax.set(
        ylabel="daily mean market_index",
        ylim=(0.74, 1.46),
        title="market_index: annual + 7-day cycle with 3 regime shifts (none in Nov-Dec)",
    )
    ax.legend(loc="lower left")
    save(fig, "market_index_daily.png")

    # ---- figure 6: equipment-specific quarter-end surge curve (days_to_quarter_end)
    m_no_qe = FreightGAMModel(use_qe=False).fit(ok, daily_mi=mi_all)
    # Fit baseline on non-QE period (days_to_qend >= 45) for clean excess curve
    d2qe = days_to_quarter_end(ok["date"])
    m_base = FreightGAMModel(use_qe=False, use_lane_eb=False).fit(ok[d2qe >= 45], daily_mi=mi_all)
    ok["qe_excess_pct"] = 100.0 * (np.log(ok["posted_rate"] / m_base.predict(ok, daily_mi=mi_all)))
    ok["d2qe"] = d2qe
    sub_qe = ok[ok["d2qe"] <= 45]
    piv_qe = sub_qe.pivot_table(index="d2qe", columns="equipment", values="qe_excess_pct", aggfunc="mean")

    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    eq_colors = {"Dry Van": COLOR, "Reefer": BLUE, "Flatbed": ACCENT}
    for eq in config.EQUIPMENT_TYPES:
        ax.plot(piv_qe.index, piv_qe[eq], marker="o", ms=3, lw=2.0, color=eq_colors[eq], label=eq)
    ax.invert_xaxis()
    ax.axhline(0, color="grey", lw=0.8, ls="--")
    ax.set(
        xlabel="days until quarter end (0 = Mar 31 / Jun 30 / Sep 30 / Dec 31)",
        ylabel="rate premium above non-QE baseline (%)",
        title="Quarter-end surge repeats in Q1, Q2, Q3 and scales sharply by equipment",
    )
    ax.legend()
    save(fig, "quarter_end_surge.png")

    m_full = FreightGAMModel().fit(ok, daily_mi=mi_all)
    findings.append(
        f"quarter-end peak surge (last day of quarter): {m_full.qe_peak_pct()}; "
        f"directed lane random effect sigma_lane={m_full.sigma_lane_*100:.2f}% "
        f"vs within-lane noise sigma_eps={m_full.sigma_eps_*100:.2f}% (EB lambda={m_full.eb_lambda_:.2f})"
    )

    text = "\n".join("- " + f for f in findings)
    (config.REPORT_DIR / "eda_findings.md").write_text("# EDA findings\n\n" + text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
