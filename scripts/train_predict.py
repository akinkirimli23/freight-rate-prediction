"""Train the final model on all labelled data and write the submission files.

Usage:  python scripts/train_predict.py

Outputs
  validation_predictions.csv          load_id,predicted_rate for all 12,000 loads
  data/december_chart_inputs.csv      predicted_rate column filled (31 rows)
  models/model.pkl                    fitted model
  reports/final_model.json            model summary, trend, QE peaks, regime jumps, EB stats
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freight import config  # noqa: E402
from freight.data import (  # noqa: E402
    add_coordinates,
    city_coordinates,
    clean,
    daily_market,
    daily_market_index,
    december_inputs,
    load_csv,
    weight_medians,
)
from freight.model import FreightGAMModel, flag_outliers  # noqa: E402


def main() -> None:
    train_raw = load_csv(config.TRAIN_PATH)
    val_raw = load_csv(config.VALIDATION_PATH)

    # ---- clean & screen outliers (training statistics only)
    med = weight_medians(train_raw)
    train = clean(train_raw, med)
    val = clean(val_raw, med)
    mi_all = daily_market_index(train, val)

    outliers = flag_outliers(train)
    print(f"training rows {len(train):,}; label outliers removed {outliers.sum()} ({outliers.mean():.2%})")

    # ---- train final FreightGAMModel
    model = FreightGAMModel().fit(train[~outliers], daily_mi=mi_all)
    cm = model.coef_map()
    print(f"estimated annual trend: {model.annual_trend_pct:+.2f}%/yr")
    print(f"quarter-end peak surge: {model.qe_peak_pct()}")
    print(f"detected market_index regime jumps: {model.detected_regime_jumps(mi_all)}")
    print(
        f"empirical Bayes lane shrinkage: lambda={model.eb_lambda_:.2f} "
        f"(sigma_eps={model.sigma_eps_*100:.2f}%, sigma_lane={model.sigma_lane_*100:.2f}%)"
    )

    # ---- validation predictions, in template order
    val["predicted_rate"] = model.predict(val, daily_mi=mi_all)
    template = pd.read_csv(config.TEMPLATE_PATH)
    if set(template["load_id"]) != set(val["load_id"]):
        raise SystemExit("template and validation.csv load_ids differ")
    sub = template[["load_id"]].merge(val[["load_id", "predicted_rate"]], on="load_id", how="left")
    if sub["predicted_rate"].isna().any() or (sub["predicted_rate"] <= 0).any():
        raise SystemExit("missing or non-positive predictions")
    sub["predicted_rate"] = sub["predicted_rate"].round(2)
    sub.to_csv(config.PREDICTIONS_PATH, index=False, lineterminator="\n")
    print(
        f"wrote {config.PREDICTIONS_PATH.name}: {len(sub):,} rows, "
        f"median ${sub.predicted_rate.median():,.0f}, "
        f"range ${sub.predicted_rate.min():,.0f}-${sub.predicted_rate.max():,.0f}"
    )

    # ---- December chart: one fixed load, every day of December
    original = pd.read_csv(config.DECEMBER_PATH)
    columns = list(original.columns)
    dec = december_inputs(config.DECEMBER_PATH, daily_market(val))
    dec = add_coordinates(dec, city_coordinates(train_raw, val_raw))
    dec = clean(dec, med)
    original["predicted_rate"] = np.round(model.predict(dec, daily_mi=mi_all), 2)
    original[columns].to_csv(config.DECEMBER_PATH, index=False, lineterminator="\n")
    print(
        f"filled {config.DECEMBER_PATH.name}: "
        f"${original.predicted_rate.min():.2f}-${original.predicted_rate.max():.2f} "
        f"(Dec 1 ${original.predicted_rate.iloc[0]:.2f} -> Dec 31 ${original.predicted_rate.iloc[-1]:.2f})"
    )

    # ---- artefacts
    config.MODEL_DIR.mkdir(exist_ok=True)
    with open(config.MODEL_DIR / "model.pkl", "wb") as f:
        pickle.dump({"model": model, "weight_medians": med, "daily_mi": mi_all}, f)
    config.REPORT_DIR.mkdir(exist_ok=True)
    lf_eb = float(model.lane_effects_.get("Lexington->Fort Wayne", 0.0))
    (config.REPORT_DIR / "final_model.json").write_text(
        json.dumps(
            {
                "model_class": "FreightGAMModel",
                "training_rows": int(len(train)),
                "clean_training_rows": int((~outliers).sum()),
                "label_outliers_removed": int(outliers.sum()),
                "trend_slope_log_per_day": round(float(model.slope), 8),
                "trend_pct_per_year": round(float(model.annual_trend_pct), 3),
                "market_index_base_slope": round(float(cm["mi_c"]), 5),
                "market_index_shock_extra_slope": round(float(cm["mi_shock"]), 5),
                "detected_regime_jumps": model.detected_regime_jumps(mi_all),
                "quarter_end_peak_pct": {k: float(v) for k, v in model.qe_peak_pct().items()},
                "eb_shrinkage_lambda": round(float(model.eb_lambda_), 3),
                "sigma_eps_pct": round(float(model.sigma_eps_ * 100.0), 3),
                "sigma_lane_pct": round(float(model.sigma_lane_ * 100.0), 3),
                "seen_lanes_count": int(len(model.lane_effects_)),
                "lexington_fort_wayne_lane_effect_pct": round(100.0 * (np.exp(lf_eb) - 1.0), 3),
                "december_market_index": dec.set_index(dec["date"].dt.strftime("%Y-%m-%d"))[
                    "market_index"
                ]
                .round(4)
                .to_dict(),
                "december_predictions": dict(
                    zip(original["date"], original["predicted_rate"].astype(float))
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
