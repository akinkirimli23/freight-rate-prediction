"""Does the model generalise to cities it never saw?

validation.csv has 8 cities absent from training (12.1% of validation rows).
We simulate that in the Sep-Oct time fold: pick 8 training cities at random,
delete every training load that touches them, and compare test error on loads
that touch those cities ("unseen city") with the rest ("seen cities"),
comparing the final FreightGAMModel with the legacy LightGBM model across 5 seeds.

Usage:  python scripts/unseen_city_check.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freight import config  # noqa: E402
from freight.data import clean, daily_market_index, load_csv, weight_medians  # noqa: E402
from freight.features import FEATURES  # noqa: E402
from freight.model import FreightGAMModel, LGBMRateModel, flag_outliers  # noqa: E402
from freight.validation import metrics, time_folds  # noqa: E402


def main() -> None:
    raw = load_csv(config.TRAIN_PATH)
    _, tr_mask, te_mask = list(time_folds(raw["date"]))[-1]
    med = weight_medians(raw[tr_mask])
    tr_full = clean(raw[tr_mask], med)
    te_full = clean(raw[te_mask], med)
    mi_f3 = daily_market_index(tr_full, te_full)

    tr = tr_full[~flag_outliers(tr_full)]
    te = te_full[~flag_outliers(clean(raw, med))[te_mask]]
    cities = sorted(set(raw.pickup) | set(raw.delivery))

    models = {
        "gam_final": lambda a, b: FreightGAMModel().fit(a, daily_mi=mi_f3).predict(b, daily_mi=mi_f3),
        "lgbm_legacy": lambda a, b: LGBMRateModel(features=FEATURES + ["quote_signal"]).fit(a).predict(b),
    }

    rows = []
    for seed in range(5):
        held = list(np.random.default_rng(seed).choice(cities, 8, replace=False))
        touches_tr = tr.pickup.isin(held) | tr.delivery.isin(held)
        touches_te = (te.pickup.isin(held) | te.delivery.isin(held)).to_numpy()
        y = te[config.TARGET].to_numpy()
        print(f"\nseed {seed} held out: {', '.join(held)}", flush=True)
        for mname, fn in models.items():
            pred = fn(tr[~touches_tr], te)
            for group, mask in (("unseen city", touches_te), ("seen cities", ~touches_te)):
                r = metrics(y[mask], pred[mask])
                rows.append({"model": mname, "seed": seed, "group": group, "rows": int(mask.sum()), **r})
                print(
                    f"  {mname:12s} {group:12s} n={mask.sum():5d}  "
                    f"MAPE {r['MAPE_%']:.3f}%  MAE ${r['MAE']:5.2f}  bias {r['bias_%']:+.2f}%",
                    flush=True,
                )

    res = pd.DataFrame(rows)
    summary = res.groupby(["model", "group"])[["rows", "MAE", "MAPE_%", "bias_%"]].mean().round(3)
    config.REPORT_DIR.mkdir(exist_ok=True)
    res.to_csv(config.REPORT_DIR / "unseen_city_check.csv", index=False)
    (config.REPORT_DIR / "unseen_city_check.md").write_text(
        "# Unseen-city check (Sep-Oct fold, 8 cities removed from training, 5 seeds)\n\n"
        + summary.to_markdown()
        + "\n",
        encoding="utf-8",
    )
    print("\n" + summary.to_string())


if __name__ == "__main__":
    main()
