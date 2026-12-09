# EDA findings

- train 48,000 rows 2025-01-01..2025-10-31; validation 12,000 rows 2025-11-01..2025-12-31
- train: negative weight 292, missing weight 300, missing market_index 374
- validation: negative weight 145, missing weight 165, missing market_index 249
- cities in validation never seen in training (8): Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego (1,447 rows = 12.1% of validation; 10,539 rows = 87.8% are on exact seen directed lanes)
- Laredo (unseen city, 195 val rows) sits at lat=25.50, outside the training latitude range [28.36, 44.30]
- market_index std within a day 0.025 vs across days 0.167
- market_index mean: train 1.083, validation 0.927
- label outliers (>1.5x off an out-of-fold prediction, excluding quote_signal): 677 (1.41%)
- quote_signal target-leakage trap: monthly corr(quote_signal, rate/distance) flips 01:+1.00, 02:+1.00, 03:+1.00, 04:-0.99, 05:-0.99, 06:+1.00, 07:-0.99, 08:-0.02, 09:+1.00, 10:-0.99; in Aug and validation (Nov-Dec) corr with log(distance) is ~0.01 (pure N(2.05, 0.22) noise)
- detected market_index regime jumps (causal, feature-only): 2025-04-16 (+0.111), 2025-07-25 (-0.171), 2025-10-03 (+0.125); zero jumps in Nov-Dec validation
- monthly residual without time term (%): 2025-01: -3.2, 2025-02: -2.8, 2025-03: -0.2, 2025-04: -1.5, 2025-05: -0.5, 2025-06: +2.2, 2025-07: +0.3, 2025-08: +0.3, 2025-09: +3.0, 2025-10: +2.5
- quarter-end peak surge (last day of quarter): {'Dry Van': 2.684, 'Flatbed': 8.743, 'Reefer': 5.494}; directed lane random effect sigma_lane=1.01% vs within-lane noise sigma_eps=1.42% (EB lambda=1.99)
