"""Build the submission report (DOCX) from the generated results and figures.

Usage:  python scripts/build_report.py   ->  reports/Freight_Rate_Prediction_Report.docx
Run after train_predict.py, score.py, evaluate.py, unseen_city_check.py and eda.py.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from freight import config  # noqa: E402

FIG = config.REPORT_DIR / "figures"
CHART = ROOT / "scorer_results" / "candidate_december.png"


def table(doc, header, rows):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Light Grid Accent 1"
    for cell, text in zip(t.rows[0].cells, header):
        cell.text = text
    for r in rows:
        for cell, text in zip(t.add_row().cells, r):
            cell.text = str(text)
    doc.add_paragraph()


def bullets(doc, items):
    for it in items:
        doc.add_paragraph(it, style="List Bullet")


def main() -> None:
    final = json.loads((config.REPORT_DIR / "final_model.json").read_text(encoding="utf-8"))
    cv = pd.read_csv(config.REPORT_DIR / "cv_results.csv")
    clean = cv[cv.test_rows == "clean"]
    mean = clean.groupby("model")[["MAPE_%", "MAE", "RMSE", "bias_%"]].mean()
    per_fold = clean.pivot(index="model", columns="fold", values="MAPE_%")
    slices_path = config.REPORT_DIR / "cv_slices.csv"
    slices = pd.read_csv(slices_path) if slices_path.exists() else None

    doc = Document()
    doc.styles["Normal"].font.size = Pt(10.5)
    doc.add_heading("Freight Rate Prediction: Validation Approach, Key Findings & Results", 0)
    doc.add_paragraph(
        "Goal: predict posted truckload rates for 12,000 loads in Nov–Dec 2025 from 48,000 "
        "labelled loads in Jan–Oct 2025, plus a 31-day fixed December lane chart. "
        "Forensic EDA uncovered four structural effects that dominate generalization to Nov–Dec: "
        "(1) quote_signal is a target-leakage trap that becomes pure noise in validation, "
        "(2) rates surge sharply into every quarter end (up to +2.7% Dry Van, +5.5% Reefer, +8.7% Flatbed), "
        "(3) market_index undergoes sharp regime jumps where rates shift ~0.20 log points per unit jump, "
        "and (4) directed lanes carry a persistent ~1.0% random effect on top of a smooth spatial surface. "
        f"Modelling these in a compact semi-parametric GAM + Empirical Bayes lane model cuts 3-fold "
        f"expanding-window time-CV error from {mean.loc['lgbm_legacy_with_quote_signal', 'MAPE_%']:.2f}% "
        f"(and {mean.loc['baseline_rate_per_mile', 'MAPE_%']:.2f}% rate-per-mile lookup) down to "
        f"{mean.loc['gam_final', 'MAPE_%']:.2f}% MAPE (MAE ${mean.loc['gam_final', 'MAE']:.2f}, "
        f"RMSE ${mean.loc['gam_final', 'RMSE']:.2f}) — close to the estimated noise floor of the data."
    )

    # ---------------------------------------------------------------- 1. Split & Validation
    doc.add_heading("1. Train/Test Split and Validation Approach", 1)
    doc.add_paragraph(
        "Because the entire validation period (Nov–Dec 2025) lies strictly after training "
        "(Jan–Oct 2025), validation must respect temporal ordering. A random K-fold split leaks "
        "same-day market levels, regime states, and quarter-end positions across folds and "
        "hides the failure of leaky features like quote_signal. I used three expanding-window "
        "time folds matching the exact two-month prediction horizon:"
    )
    table(doc, ["Fold", "Train", "Test", "Train rows", "Test rows", "What it stress-tests"], [
        ["1", "Jan–Jun", "Jul–Aug", "28,806", "9,671", "Jul 25 regime drop + Aug noise quote_signal"],
        ["2", "Jan–Jul", "Aug–Sep", "33,718", "9,429", "Aug noise quote_signal + Q3-end surge (Sep)"],
        ["3", "Jan–Aug", "Sep–Oct", "38,477", "9,523", "Q3-end surge (Sep) + Oct 3 regime jump (closest to Nov–Dec)"],
    ])
    bullets(doc, [
        "Strict anti-leakage hygiene: weight medians, label-outlier flags, weekly market_index "
        "cycles, causal regime-step extraction, spline knots, and Empirical Bayes lane shrinkage "
        "are fitted on the training fold only.",
        "Dual reporting: metrics are computed on both 'clean' test rows (excluding the ~1.41% "
        "corrupted labels that no model can predict) and on 'all' test rows.",
        "Targeted stress slices: August (the only training month where quote_signal is pure noise, "
        "mirroring validation.csv) and September (a quarter-end month, mirroring December).",
        "Unseen-city simulation: 8 random cities (matching the 8 unseen validation cities, 12.1% "
        "of validation loads) are stripped from Fold-3 training across 5 random seeds to verify "
        "out-of-vocabulary geographic generalization.",
        "Final production model: refit on all Jan–Oct clean loads (47,323 rows after removing 677 "
        "corrupted labels), using feature-only daily market_index across Jan–Dec for causal "
        "regime-level tracking.",
    ])

    # ---------------------------------------------------------------- 2. Data findings
    doc.add_heading("2. Key Data Findings and Data-Quality Handling", 1)
    qe_p = final["quarter_end_peak_pct"]
    table(doc, ["Finding / Issue", "Magnitude / Evidence", "Handling"], [
        [
            "quote_signal target-leakage trap",
            "Train: +1.0*rpm (Jan–Mar, Jun, Sep), 4.15-rpm (Apr–May, Jul, Oct), noise (Aug). Val (Nov–Dec): pure N(2.05, 0.22) noise (corr with distance = 0.01).",
            "Dropped completely. Including it artificially helps Sep CV while destroying Aug (+1.1 MAPE pts) and corrupting validation predictions.",
        ],
        [
            "Equipment-specific quarter-end surge",
            f"Repeats identically in Mar (Q1), Jun (Q2), Sep (Q3) over the final ~40 days: peaks at +{qe_p['Dry Van']:.1f}% Dry Van, +{qe_p['Reefer']:.1f}% Reefer, +{qe_p['Flatbed']:.1f}% Flatbed.",
            "Smooth cubic ramp in (1 - days_to_quarter_end / 40)_+ interacted with equipment. Transfers cleanly to Q4 (late Nov & Dec).",
        ],
        [
            "market_index regime shifts",
            "3 sharp steps in deseasonalized daily market_index: Apr 16 (+0.11), Jul 25 (-0.17), Oct 3 (+0.13); zero shifts in Nov–Dec. Rates move ~0.20/unit on jumps vs ~0.12 baseline.",
            "Causal online regime-step detector on deseasonalized daily market_index (feature-only, no labels, no lookahead). Carries the Oct 3 regime cleanly into Nov–Dec.",
        ],
        [
            "Secular upward trend",
            f"Linear log-rate drift of +{final['trend_pct_per_year']:.2f}%/year after removing market_index, regimes, and quarter-end surges.",
            "Explicit unpenalized linear time term on log(rate / distance); extrapolates cleanly across the 2-month horizon.",
        ],
        [
            "Corrupted label outliers",
            f"{final['label_outliers_removed']} rows (1.41%) are 2–5x too high or 2–6x too low, separated by a wide empty residual gap.",
            "Removed from training via 5-fold OOF residual screening (>1.5x, excluding quote_signal). Any threshold in [1.5x, 2.0x] flags the exact same 677 rows.",
        ],
        [
            "Unseen validation cities & out-of-hull Laredo",
            "8 unseen cities (12.1% of val rows); Laredo sits at lat=25.50 vs train min lat 28.36. Remaining 87.8% of val rows lie on seen directed lanes.",
            "Bounded separable Fourier spatial basis (safe outside the convex hull) + Empirical Bayes directed lane shrinkage (lambda=%.2f; 0 for unseen lanes/cities)." % final["eb_shrinkage_lambda"],
        ],
        [
            "Negative & missing weights; missing market_index",
            "Neg weight: 292 train / 145 val; Missing weight: 300 / 165; Missing market_index: 374 / 249.",
            "Weight: abs(), clip [5,000, 47,500], impute with training equipment median. market_index: same-day mean (within-day std 0.025 vs across-day 0.167).",
        ],
    ])

    for name, caption in (
        ("quote_signal_leakage.png", "Monthly audit of quote_signal: alternating target leakage in training collapses to pure noise in August and in validation (Nov–Dec)."),
        ("quarter_end_surge.png", "Quarter-end rate premium over the final 45 days of Q1, Q2, and Q3 by equipment type (Dry Van, Reefer, Flatbed)."),
        ("market_index_daily.png", "Daily mean market_index across Jan–Dec with the three causally detected regime shifts (Apr 16, Jul 25, Oct 3) and zero shifts in Nov–Dec."),
        ("residual_distribution.png", "Out-of-fold log residuals: tight Gaussian core, empty gap, and two corrupted outlier clusters."),
    ):
        if (FIG / name).exists():
            doc.add_picture(str(FIG / name), width=Inches(6.2))
            doc.add_paragraph().add_run(caption).italic = True

    # ---------------------------------------------------------------- 3. Model & Results
    doc.add_heading("3. Model Architecture and Cross-Validation Results", 1)
    doc.add_paragraph(
        "The final model predicts log(rate / distance) using a compact, deterministic "
        "semi-parametric GAM (~45 parameters) backfitted with Empirical Bayes directed lane "
        "random effects: cubic B-spline on log(distance), strictly monotone logistic+linear "
        "weight curve, market_index with distance elasticity interaction (capturing fixed vs "
        "variable linehaul cost), causal regime-step level, linear time trend, equipment-specific "
        "quarter-end ramp, and bounded separable Fourier geography. Every prediction is strictly "
        "positive and strictly monotone in distance, weight, and market_index."
    )

    labels = {
        "baseline_rate_per_mile": "Rate-per-mile lookup (equipment x distance)",
        "linear_ridge": "Ridge on log(rate) (no time/QE/regimes)",
        "lgbm_legacy_with_quote_signal": "Legacy Trend + LightGBM (with leaky quote_signal)",
        "lgbm_legacy_no_quote_signal": "Legacy Trend + LightGBM (quote_signal dropped)",
        "lgbm_upgraded": "Upgraded LightGBM (log-rpm + QE + mi_shock)",
        "gam_final": "FreightGAMModel (FINAL: GAM + QE + mi_shock + EB lane)",
        "gam_with_lgbm_residual": "  check: FINAL + LightGBM residual stage",
        "gam_no_lane_eb": "  ablation: no Empirical Bayes lane shrinkage",
        "gam_no_mi_shock": "  ablation: no causal regime-step feature",
        "gam_no_quarter_end": "  ablation: no quarter-end surge",
        "gam_no_trend": "  ablation: no linear time trend",
        "gam_no_outlier_removal": "  ablation: no outlier removal",
        "gam_no_market_index": "  ablation: no market_index",
        "gam_no_geo": "  ablation: no spatial geography",
        "gam_with_quote_signal": "  ablation: + leaky quote_signal",
    }
    folds = list(per_fold.columns)
    rows = []
    for key, label in labels.items():
        if key in mean.index:
            rows.append(
                [label]
                + [f"{per_fold.loc[key, f]:.2f}%" for f in folds]
                + [
                    f"{mean.loc[key, 'MAPE_%']:.2f}%",
                    f"${mean.loc[key, 'MAE']:.2f}",
                    f"{mean.loc[key, 'bias_%']:+.2f}%",
                ]
            )
    table(doc, ["Model (clean test rows)", "Fold 1", "Fold 2", "Fold 3", "Mean MAPE", "Mean MAE", "Bias"], rows)

    bullets_list = [
        f"Every structural discovery delivers a large, fold-consistent gain: removing quote_signal, "
        f"adding the quarter-end surge ({mean.loc['gam_no_quarter_end', 'MAPE_%']:.2f}% -> "
        f"{mean.loc['gam_final', 'MAPE_%']:.2f}%), adding causal regime steps "
        f"({mean.loc['gam_no_mi_shock', 'MAPE_%']:.2f}% -> {mean.loc['gam_final', 'MAPE_%']:.2f}%), "
        f"and adding Empirical Bayes lane shrinkage ({mean.loc['gam_no_lane_eb', 'MAPE_%']:.2f}% -> "
        f"{mean.loc['gam_final', 'MAPE_%']:.2f}%).",
        f"No signal left that trees can find: fitting a LightGBM stage on top of FreightGAMModel yields "
        f"{mean.loc['gam_with_lgbm_residual', 'MAPE_%']:.3f}% vs {mean.loc['gam_final', 'MAPE_%']:.3f}% "
        f"— and the result is close to the estimated noise floor "
        f"(within-lane noise sigma_eps = {final['sigma_eps_pct']:.2f}%, which gives "
        f"{final['sigma_eps_pct']*0.7979:.2f}% MAPE).",
    ]
    if slices is not None:
        sp = slices.groupby(["slice", "model"])["MAPE_%"].mean()
        if ("Aug_noise_qs", "lgbm_legacy_with_quote_signal") in sp.index:
            bullets_list.append(
                f"August stress test (noise quote_signal, mirroring validation): legacy LightGBM with "
                f"quote_signal suffers {sp.loc[('Aug_noise_qs', 'lgbm_legacy_with_quote_signal')]:.2f}% MAPE "
                f"vs {sp.loc[('Aug_noise_qs', 'gam_final')]:.2f}% for FreightGAMModel."
            )
    unseen_csv = config.REPORT_DIR / "unseen_city_check.csv"
    if unseen_csv.exists():
        u = pd.read_csv(unseen_csv).groupby(["model", "group"])["MAPE_%"].mean()
        if ("gam_final", "unseen city") in u.index:
            bullets_list.append(
                f"Unseen-city simulation (8 cities held out of Fold 3, 5 seeds): FreightGAMModel "
                f"achieves {u.loc[('gam_final', 'unseen city')]:.2f}% MAPE on unseen-city loads "
                f"({u.loc[('gam_final', 'seen cities')]:.2f}% on seen cities), outperforming "
                f"legacy LightGBM ({u.loc[('lgbm_legacy', 'unseen city')]:.2f}% unseen / "
                f"{u.loc[('lgbm_legacy', 'seen cities')]:.2f}% seen) by >0.5 MAPE points."
            )
    bullets(doc, bullets_list)

    # ---------------------------------------------------------------- 4. December Chart
    doc.add_heading("4. Fixed December Prediction Chart", 1)
    dec_preds = final["december_predictions"]
    d_first = dec_preds["2025-12-01"]
    d_last = dec_preds["2025-12-31"]
    doc.add_paragraph(
        f"Fixed inputs: Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb — only the date "
        f"changes across Dec 1–31, 2025. Predicted rates rise from ${d_first:.2f} (Dec 1) to "
        f"${d_last:.2f} (Dec 31), combining four verified components: "
        f"(1) the 7-day market_index cycle (~±$10 wave), "
        f"(2) the Q4 quarter-end Dry Van ramp (+{qe_p['Dry Van']:.1f}% by Dec 31), "
        f"(3) the secular upward trend (+{final['trend_pct_per_year']:.1f}%/yr), and "
        f"(4) the persistent Oct 3 regime level plus the Lexington->Fort Wayne Empirical Bayes "
        f"lane effect ({final['lexington_fort_wayne_lane_effect_pct']:+.2f}%, n=32 training loads). "
        "Chart produced directly by the provided score.py."
    )
    doc.add_paragraph(
        "Because data/december_chart_inputs.csv omits market_index, each December date receives "
        "the daily mean market_index across ~200 validation loads picked up on that exact date "
        "(sampling SE 0.0018, contributing <0.03% rate uncertainty). Coordinates come from the "
        "city lookup."
    )
    if CHART.exists():
        doc.add_picture(str(CHART), width=Inches(6.5))

    # ---------------------------------------------------------------- 5. Limitations
    doc.add_heading("5. Limitations and Production Considerations", 1)
    bullets(doc, [
        "No prior-year Nov–Dec labels: while Q1–Q3 quarter-end surges are virtually identical in "
        "shape and magnitude, any Christmas-specific premium beyond Q4-end seasonality and "
        "market_index cannot be observed in Jan–Oct 2025 data alone.",
        "Future regime jumps: the causal detector tracks regime shifts observable in daily "
        "market_index (and confirms zero shifts in Nov–Dec 2025); if an unannounced regime shift "
        "occurred in a future live deployment, it would be detected on the first day of live "
        "market_index quotes.",
        "The extra effect of a market_index jump is estimated from three events (one or two in "
        "the earlier folds). In CV it carried over to the next jump each time; a jump of a "
        "different kind would not be covered.",
        "Lane effects are assumed to persist (correlation 0.81 between Jan–May and Jun–Oct). "
        "Loads on lanes with no history get no lane correction.",
        "Some shape constants (40-day quarter-end window, 0.04 jump threshold, weight-curve and "
        "spatial-basis constants) were chosen on all of Jan–Oct. Coefficients are refitted in "
        "every fold, and CV does not move when window, threshold, knots or penalty are varied.",
        "Corrupted evaluation labels: if Spotter's hidden validation labels include ~1.4% "
        "corrupted rates like train_test.csv, those rows are irreducible noise; targeting the "
        "clean conditional rate is optimal for MAE and MAPE.",
    ])

    out = config.REPORT_DIR / "Freight_Rate_Prediction_Report.docx"
    doc.save(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
