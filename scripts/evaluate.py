"""Time-based cross-validation of baselines, LightGBM, FreightGAMModel and ablations.

Usage:  python scripts/evaluate.py [--quick] [--last-fold]
Writes reports/cv_results.csv and reports/cv_results.md.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freight import config  # noqa: E402
from freight.data import clean, daily_market_index, load_csv, weight_medians  # noqa: E402
from freight.features import FEATURES  # noqa: E402
from freight.model import (  # noqa: E402
    FreightGAMModel,
    LGBMRateModel,
    LinearBaseline,
    RatePerMileBaseline,
    flag_outliers,
)
from freight.validation import metrics, time_folds  # noqa: E402


def candidates(quick: bool):
    c = {
        "baseline_rate_per_mile": (lambda: RatePerMileBaseline(), True),
        "linear_ridge": (lambda: LinearBaseline(), True),
        "lgbm_legacy_with_quote_signal": (
            lambda: LGBMRateModel(features=FEATURES + ["quote_signal"]),
            True,
        ),
        "lgbm_legacy_no_quote_signal": (lambda: LGBMRateModel(features=FEATURES), True),
        "lgbm_upgraded": (
            lambda: LGBMRateModel(
                features=FEATURES + ["days_to_qend"],
                target_mode="log_rpm",
                use_mi_shock=True,
                max_bin=1023,
            ),
            True,
        ),
        "gam_final": (lambda: FreightGAMModel(), True),
    }
    if not quick:
        c.update({
            "gam_with_lgbm_residual": (lambda: FreightGAMModel(use_lgbm_residual=True), True),
            "gam_no_lane_eb": (lambda: FreightGAMModel(use_lane_eb=False), True),
            "gam_no_mi_shock": (lambda: FreightGAMModel(use_mi_shock=False), True),
            "gam_no_quarter_end": (lambda: FreightGAMModel(use_qe=False), True),
            "gam_no_trend": (lambda: FreightGAMModel(use_trend=False), True),
            "gam_no_outlier_removal": (lambda: FreightGAMModel(), False),
            "gam_no_market_index": (lambda: FreightGAMModel(use_market_index=False), True),
            "gam_no_geo": (lambda: FreightGAMModel(use_geo=False), True),
            "gam_with_quote_signal": (lambda: FreightGAMModel(use_quote_signal=True), True),
        })
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="only baselines + main models")
    ap.add_argument("--last-fold", action="store_true", help="only the Sep-Oct fold")
    args = ap.parse_args()

    raw = load_csv(config.TRAIN_PATH)
    # Diagnostic only: global out-of-fold outlier flags, used to report metrics
    # on the *clean* part of each test fold. Training rows are always cleaned
    # with flags computed from the training fold alone.
    global_clean = clean(raw, weight_medians(raw))
    test_outlier = flag_outliers(global_clean)
    print(f"label outliers in full data: {test_outlier.sum()} ({test_outlier.mean():.2%})")

    rows = []
    special_rows = []
    folds = list(time_folds(raw["date"]))
    if args.last_fold:
        folds = folds[-1:]
    for fold, tr_mask, te_mask in folds:
        med = weight_medians(raw[tr_mask])
        tr = clean(raw[tr_mask], med)
        te = clean(raw[te_mask], med)
        mi_upto = daily_market_index(tr, te)
        tr_out = flag_outliers(tr)
        te_ok = ~test_outlier[te_mask]
        print(f"\n{fold}: train {len(tr):,} (outliers removed {tr_out.sum()}), test {len(te):,}")

        for name, (make, drop_outliers) in candidates(args.quick).items():
            t0 = time.time()
            tr_fit = tr[~tr_out] if drop_outliers else tr
            model = make().fit(tr_fit, daily_mi=mi_upto)
            pred = model.predict(te, daily_mi=mi_upto)
            y = te[config.TARGET].to_numpy()
            for subset, mask in (("clean", te_ok), ("all", np.ones(len(te), bool))):
                rows.append({
                    "fold": fold,
                    "model": name,
                    "test_rows": subset,
                    **metrics(y[mask], pred[mask]),
                })

            # Targeted stress slices on clean test rows:
            # - August: only training month where quote_signal is pure noise (like validation.csv)
            # - September: quarter-end surge month (like December in validation.csv)
            for label, month_num in (("Aug_noise_qs", 8), ("Sep_quarter_end", 9)):
                smask = te_ok & (te["date"].dt.month == month_num).to_numpy()
                if smask.any():
                    special_rows.append({
                        "fold": fold,
                        "slice": label,
                        "model": name,
                        **metrics(y[smask], pred[smask]),
                    })

            r = rows[-2]
            slope = getattr(model, "annual_trend_pct", None)
            extra = f"  trend {slope:+.1f}%/yr" if slope else ""
            print(
                f"  {name:32s} MAE {r['MAE']:6.2f}  MAPE {r['MAPE_%']:5.3f}%  "
                f"bias {r['bias_%']:+.2f}%{extra}  ({time.time() - t0:.1f}s)",
                flush=True,
            )

    res = pd.DataFrame(rows)
    config.REPORT_DIR.mkdir(exist_ok=True)
    suffix = ("_quick" if args.quick else "") + ("_lastfold" if args.last_fold else "")
    res.to_csv(config.REPORT_DIR / f"cv_results{suffix}.csv", index=False)

    summary = (
        res.groupby(["test_rows", "model"])[["MAE", "RMSE", "MAPE_%", "MedAPE_%", "bias_%"]]
        .mean()
        .round(3)
        .sort_values(["test_rows", "MAPE_%"])
    )
    last = (
        res[res.fold.str.contains("M09-M10")]
        .set_index(["test_rows", "model"])[["MAE", "RMSE", "MAPE_%", "bias_%"]]
        .round(3)
    )

    spec_md = ""
    if special_rows:
        sp = pd.DataFrame(special_rows)
        sp.to_csv(config.REPORT_DIR / f"cv_slices{suffix}.csv", index=False)
        sp_piv = (
            sp.groupby(["slice", "model"])[["MAPE_%", "MAE", "bias_%"]]
            .mean()
            .round(3)
            .sort_values(["slice", "MAPE_%"])
        )
        spec_md = (
            "\n\n## Stress slices (clean test rows)\n\n"
            "* `Aug_noise_qs`: August (folds 1 & 2) — the only training month where `quote_signal` is pure random noise, mirroring `validation.csv`.\n"
            "* `Sep_quarter_end`: September (folds 2 & 3) — quarter-end surge month, mirroring December in `validation.csv`.\n\n"
            + sp_piv.to_markdown()
            + "\n"
        )

    with open(config.REPORT_DIR / f"cv_results{suffix}.md", "w", encoding="utf-8") as f:
        f.write("# Time-based CV results\n\nMean over 3 expanding-window folds (2-month horizon).\n")
        f.write("`clean` = test rows that are not label outliers; `all` = every test row.\n\n")
        f.write(summary.to_markdown() + "\n\n## Fold 3 only (train Jan-Aug, test Sep-Oct)\n\n")
        f.write(last.to_markdown() + spec_md)

    print("\n", summary.to_string())


if __name__ == "__main__":
    main()
