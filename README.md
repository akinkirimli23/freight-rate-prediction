# Freight Rate Prediction

Predicts the posted rate (USD) of a truckload from lane, equipment, weight, date,
and market signals. Trained on 48,000 loads from Jan–Oct 2025 to predict 12,000
loads in Nov–Dec 2025 plus a 31-day fixed December lane chart.

**Result:** in strict expanding-window time validation (2-month horizon),
`FreightGAMModel` achieves **1.19% mean MAPE** across all three time folds
(**1.19% on Sep–Oct**, MAE **$27.77**, RMSE **$40.16**, bias **−0.10%**), close to
the estimated noise floor of the data (about 1.13%: the spread of rates within
a lane, if that noise is Gaussian).
For comparison, a rate-per-mile lookup gets 3.72%, a trend + LightGBM model with
leaky `quote_signal` gets 1.98% (and **2.88%** on August where `quote_signal` is
pure noise like validation), and an upgraded LightGBM with the discovered
features gets 1.31%.

---

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
python -m pip install -r requirements.txt

# put the provided files in data/ (underscore or hyphen names both work, see data/README.md):
#   train_test.csv, validation.csv, validation_predictions_template.csv, december_chart_inputs.csv

python scripts/train_predict.py   # trains, writes validation_predictions.csv, fills data/december_chart_inputs.csv
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv

python scripts/evaluate.py        # 3-fold time CV, baselines, ablations & stress slices -> reports/cv_results.md
python scripts/unseen_city_check.py                                                     # -> reports/unseen_city_check.md
python scripts/eda.py             # forensic data-quality findings and figures           -> reports/
python scripts/diagnostics.py     # segment errors, calibration, variance decomposition  -> reports/diagnostics.md
python scripts/tune.py            # regularization & structural sensitivity sweep        -> reports/tuning.md
python scripts/build_report.py    # submission report (DOCX)                             -> reports/Freight_Rate_Prediction_Report.docx
python -m pytest -q               # 26 unit & score.py output contract tests
```

`train_predict.py` finishes in ~8 seconds on a laptop CPU (the GAM itself fits in
<0.3 seconds; most of the time is 5-fold OOF outlier screening). Training is
exact and deterministic (closed-form ridge + Empirical Bayes backfitting; zero
seed variance). On a busy machine, cap LightGBM's threads with `FREIGHT_N_JOBS=6`
for the outlier screening and benchmark scripts.

## Repository layout

```
src/freight/
  config.py       paths and constants (accepts underscore or hyphen attachment names)
  data.py         loading, cleaning, training-only imputation, daily market_index helpers
  features.py     feature engineering, quarter-end basis, bounded Fourier geography, causal regime detector
  model.py        FreightGAMModel (final), LGBMRateModel & baselines, OOF outlier screening
  validation.py   expanding-window time folds, metrics
scripts/          train_predict, evaluate, unseen_city_check, eda, diagnostics, tune, build_report
tests/            26 tests (cleaning, features, causal regime, QE surge, EB lane, monotonicity, score.py contracts)
reports/          CV tables, stress slices, diagnostics, EDA figures, final_model.json, submission DOCX
scorer_results/   candidate_december.png (from the provided score.py)
score.py          provided scorer (unchanged)
```

## Key data findings and how each is handled

| # | Finding | Evidence | Handling |
|---|---------|----------|----------|
| 1 | **`quote_signal` is a target-leakage trap.** | Monthly `corr(quote_signal, rate/distance)` alternates: `+1.00` (Jan–Mar, Jun, Sep), `−0.99` (`4.15 - rpm` in Apr–May, Jul, Oct), and `−0.02` (Aug). In `validation.csv` (Nov–Dec), `corr` with `log(distance)` is `0.01` (`N(2.05, 0.22)` pure noise, identical to Aug), and `december_chart_inputs.csv` omits it (`reports/figures/quote_signal_leakage.png`). | **Excluded completely** from both outlier detection and modeling. Including it artificially improved Sep CV while degrading Aug (noise-signal) MAPE to 2.88%. |
| 2 | **Equipment-specific quarter-end surge.** | Over the final ~40 days of Q1 (Mar), Q2 (Jun), and Q3 (Sep), rates ramp up in the same way in all three quarters. The fitted peak on the final day is **+2.7% (Dry Van)**, **+5.5% (Reefer)**, and **+8.7% (Flatbed)** (`reports/figures/quarter_end_surge.png`). | Smooth cubic ramp in `(1 - days_to_quarter_end / 40)_+` interacted with equipment. Transfers directly to Q4 (late Nov & Dec) and `candidate_december.png`. |
| 3 | **Sharp `market_index` regime shifts.** | Deseasonalized daily `market_index` has 3 abrupt jumps: **Apr 16 (+0.111)**, **Jul 25 (−0.171)**, **Oct 3 (+0.125)**, and **zero jumps in Nov–Dec** (`reports/figures/market_index_daily.png`). Rates move ~`0.20` log points per unit jump vs ~`0.12` on smooth daily/weekly variation. | Causal online step detector (`extract_causal_mi_shock`): removes the training 7-day cycle and accumulates single-day jumps `> 0.04` using feature-only daily `market_index` (no labels, no lookahead). Carries the Oct 3 regime level cleanly into Nov–Dec. |
| 4 | **Secular upward trend.** | After controlling for `market_index`, regimes, and quarter-end surges, rates drift linearly upward at **+7.30%/year** (`+0.000193` log/day). | Explicit unpenalized linear time term on `log(rate / distance)`. |
| 5 | **Corrupted label outliers (1.41%).** | 677 rows are 2–5× too high or 2–6× too low, separated from the core by a wide empty gap (`reports/figures/residual_distribution.png`). Uniform across features. | Removed from training via 5-fold OOF residual screening (`> 1.5×`, excluding `quote_signal`). Every threshold in `[1.5×, 2.0×]` flags the exact same 677 rows. |
| 6 | **8 unseen validation cities (incl. out-of-hull Laredo) + persistent directed lane effects.** | 12.1% of validation rows touch 8 unseen cities (`Laredo` sits at `lat = 25.50` vs train min `28.36`); **87.8%** lie on exact seen directed lanes. ANOVA shows persistent directed lane effects (`sigma_lane = 1.01%`, independent of reverse direction `corr = +0.004`, stable across time `r = +0.81` and equipment `r = +0.80`) on top of a symmetric smooth spatial surface (`sigma_eps = 1.42%`). | **Bounded separable Fourier spatial basis** in `(lat, lon)` (extrapolates safely to Laredo without polynomial blowup) + **Empirical Bayes directed lane shrinkage** (`lambda = sigma_eps² / sigma_lane² ≈ 1.99`, automatically `0` for unseen lanes/cities). |
| 7 | **Distance × `market_index` interaction & short-haul resolution.** | Rate-per-mile falls smoothly with distance, and short-haul elasticity to `market_index` is smaller than long-haul elasticity (fixed vs variable linehaul). Predicting `log(rate)` caused tree binning errors on `< 200 mi` loads. | Target is **`log(rate / distance)`** with a cubic B-spline on `log(distance)` and `market_index × (log_distance, 1/distance)` terms. Short-haul (`<= 200 mi`) MAPE drops from 2.08% to 1.28%. |
| 8 | **Negative/missing weights & missing `market_index`.** | Negative weight: 292 train / 145 val (sign error matching positive distribution). Missing weight: 300 / 165. Missing `market_index`: 374 / 249 (within-day std 0.025 vs across-day 0.167). | Weight: `abs()`, clip `[5,000, 47,500]`, impute with training equipment median. `market_index`: fill with same-day mean. |
| 9 | **December chart inputs have no `market_index`.** | `december_chart_inputs.csv` only specifies lane, equipment, weight, and date (`2025-12-01`..`2025-12-31`). | Daily mean `market_index` of `validation.csv` loads on the exact same date (~200 loads/day, SE `0.0018`, <0.03% rate uncertainty). |

## Validation approach

Three expanding-window time folds matching the exact **2-month future horizon** of `validation.csv`:

| Fold | Train | Test | Key stress test |
|------|-------|------|-----------------|
| 1 | Jan–Jun | Jul–Aug | Jul 25 regime drop + Aug noise `quote_signal` |
| 2 | Jan–Jul | Aug–Sep | Aug noise `quote_signal` + Sep quarter-end surge |
| 3 | Jan–Aug | **Sep–Oct** | Sep quarter-end surge + Oct 3 regime jump (closest to Nov–Dec) |

* All preprocessing statistics (weight medians, outlier flags, weekly `market_index` cycle, spline knots, and Empirical Bayes variance components) are fitted **strictly on the training fold**.
* Metrics are reported on `clean` test rows (corrupted labels excluded) and on `all` test rows, plus targeted stress slices (`Aug_noise_qs` and `Sep_quarter_end`) and an **unseen-city holdout** (8 cities removed from Fold-3 training across 5 seeds).

## Results (clean test rows, 3-fold mean; Fold 3 in brackets)

| Model | Mean MAPE | Fold 3 MAPE | Mean MAE ($) | Mean RMSE ($) | Bias | Aug (noise-qs) |
|-------|----------:|------------:|-------------:|--------------:|-----:|---------------:|
| Rate-per-mile lookup | 3.72% | 3.67% | 80.91 | 110.73 | −0.28% | 3.66% |
| Ridge on `log(rate)` | 3.63% | 4.42% | 84.04 | 114.55 | −3.20% | 2.71% |
| Legacy Trend + LightGBM (with `quote_signal`) | 1.98% | 1.65% | 46.59 | 72.00 | +0.17% | **2.88%** |
| Legacy Trend + LightGBM (no `quote_signal`) | 2.13% | 1.94% | 49.85 | 72.81 | +0.28% | 2.34% |
| Upgraded LightGBM (`log_rpm` + QE + `mi_shock`) | 1.31% | 1.32% | 30.48 | 43.94 | −0.24% | 1.29% |
| **FreightGAMModel (FINAL)** | **1.19%** | **1.19%** | **27.77** | **40.16** | **−0.10%** | **1.18%** |
| Check: FINAL + LightGBM residual stage | 1.19% | 1.19% | 27.80 | 40.24 | −0.10% | 1.18% |

**Ablations of `FreightGAMModel` (3-fold mean clean MAPE):**
* Without Empirical Bayes lane shrinkage: `1.38%` (+0.19 pts)
* Without causal `market_index` regime detector: `1.43%` (+0.25 pts)
* Without outlier removal: `1.56%` (+0.37 pts)
* Without quarter-end surge: `2.95%` (+1.77 pts)
* Without linear time trend: `3.54%` (+2.36 pts)
* Without `market_index`: `6.20%` (+5.02 pts)

**Unseen-city generalization (Fold 3, 8 cities held out, 5 seeds):**
* `FreightGAMModel`: **1.19%** on seen cities / **1.38%** on unseen cities (expected for a lane with no history: about 1.39%).
* Legacy LightGBM: 1.65% on seen cities / 1.88% on unseen cities.

**Diagnostics (`reports/diagnostics.md`):**
* Every segment (equipment, distance band, weight band, market quartile, region, month, and all 10 price deciles) sits cleanly in **1.14%–1.28% MAPE** with bias within **±0.22%**.
* Daily mean residual std is **0.122%** vs **0.119%** expected if loads were independent; all US holidays lie within ±0.21%.
* Strictly monotone (`diff > 0`) in `market_index`, `weight`, and `distance` across all three equipment types (enforced via active-set non-negativity on the monotone weight basis).
* No signal left that trees can find: a LightGBM stage fitted on the residuals does not improve CV MAPE (`1.186%` → `1.187%`).

## Limitations

* **No prior-year Nov–Dec labels:** Q1–Q3 quarter-end surges are virtually identical in timing and amplitude, so transferring the curve to Q4 (December) is strongly supported; however, any Christmas-specific premium beyond Q4-end seasonality and `market_index` cannot be estimated from Jan–Oct 2025 alone.
* **The extra effect of a `market_index` jump is estimated from three events** (one or two in the earlier folds). In CV it carried over to the next jump each time: without the term, August is over-predicted by 1.2% (`reports/cv_results.md`, stress slices). A jump of a different kind would not be covered.
* **Lane effects are assumed to persist.** Between Jan–May and Jun–Oct they correlate at 0.81. 12% of validation loads touch a city with no history and get no lane correction; the expected error there is about 1.4%.
* **Some shape constants were chosen by looking at all of Jan–Oct**: the 40-day quarter-end window, the 0.04 jump threshold, the centre and width of the weight curve, and the periods of the spatial basis. Their coefficients are refitted inside every fold, and the CV score does not move when the window (35 to 45 days), the threshold (0.03 to 0.06), the spline knots or the ridge penalty are changed (`reports/tuning.md`). The weight-curve and spatial constants were not varied; without the spatial basis the score is 1.21%.
* **Corrupted evaluation labels:** if hidden validation labels contain ~1.4% corrupted outliers like `train_test.csv`, no model can predict them; predicting the clean conditional rate is optimal for MAE and MAPE.
