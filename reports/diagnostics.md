# Diagnostics (FreightGAMModel)

Fold 3: train Jan-Aug (37,944 clean rows), test Sep-Oct (9,379 clean rows).

Overall Fold 3: MAPE 1.187%  MAE $27.85  RMSE $40.35  bias -0.09%  (trend +7.19%/yr, EB lambda=1.99)

## A. Segment errors (Sep-Oct holdout)

**equipment**

| equipment   |   rows |   MAPE_% |   MAE_$ |   bias_% |
|:------------|-------:|---------:|--------:|---------:|
| Dry Van     |   5275 |     1.17 |   25.99 |    -0.08 |
| Flatbed     |   1746 |     1.24 |   30.32 |    -0.21 |
| Reefer      |   2358 |     1.17 |   30.19 |    -0.04 |

**distance_band**

| distance_band   |   rows |   MAPE_% |   MAE_$ |   bias_% |
|:----------------|-------:|---------:|--------:|---------:|
| (0, 200]        |    339 |     1.28 |    5.16 |    -0.13 |
| (200, 500]      |   1716 |     1.16 |   10.34 |    -0.07 |
| (500, 1000]     |   2927 |     1.19 |   19.76 |    -0.04 |
| (1000, 1500]    |   1735 |     1.22 |   31.19 |    -0.11 |
| (1500, 2000]    |   1149 |     1.2  |   42.44 |    -0.06 |
| (2000, 4000]    |   1513 |     1.14 |   53.55 |    -0.15 |

**weight_band**

| weight_band    |   rows |   MAPE_% |   MAE_$ |   bias_% |
|:---------------|-------:|---------:|--------:|---------:|
| (0, 15000]     |    211 |     1.2  |   28.99 |    -0.02 |
| (15000, 25000] |   1743 |     1.14 |   25.62 |     0.02 |
| (25000, 35000] |   4245 |     1.2  |   28.13 |    -0.14 |
| (35000, 45000] |   2701 |     1.19 |   29.03 |    -0.11 |
| (45000, 48000] |    479 |     1.15 |   26.43 |     0    |

**market_band**

| market_band    |   rows |   MAPE_% |   MAE_$ |   bias_% |
|:---------------|-------:|---------:|--------:|---------:|
| (0.675, 0.863] |   2345 |     1.16 |   27.09 |     0.04 |
| (0.863, 0.928] |   2345 |     1.2  |   27.61 |    -0.11 |
| (0.928, 0.992] |   2344 |     1.21 |   28.79 |    -0.13 |
| (0.992, 1.141] |   2345 |     1.18 |   27.91 |    -0.17 |

**month**

|   month |   rows |   MAPE_% |   MAE_$ |   bias_% |
|--------:|-------:|---------:|--------:|---------:|
|       9 |   4606 |     1.18 |   27.78 |     0.04 |
|      10 |   4773 |     1.19 |   27.92 |    -0.22 |

**pickup_region**

| pickup_region   |   rows |   MAPE_% |   MAE_$ |   bias_% |
|:----------------|-------:|---------:|--------:|---------:|
| West            |   1583 |     1.19 |   42.16 |    -0.09 |
| Mountain/TX     |    954 |     1.16 |   27.27 |    -0.12 |
| Central         |   3746 |     1.2  |   22.74 |    -0.06 |
| East            |   3096 |     1.17 |   26.9  |    -0.12 |

**imputed**

| imputed           |   rows |   MAPE_% |   MAE_$ |   bias_% |
|:------------------|-------:|---------:|--------:|---------:|
| original          |   9189 |     1.18 |   27.64 |    -0.09 |
| weight sign fixed |     54 |     1.08 |   24.87 |    -0.2  |
| weight/mi imputed |    136 |     1.77 |   43.75 |    -0.29 |

**lane_seen**

| lane_seen   |   rows |   MAPE_% |   MAE_$ |   bias_% |
|:------------|-------:|---------:|--------:|---------:|
| seen lane   |   9357 |     1.19 |   27.85 |    -0.09 |
| unseen lane |     22 |     1.22 |   31.11 |    -0.1  |

## B. Calibration by predicted price decile

| pred_decile          |   rows |   MAPE_% |   MAE_$ |   bias_% |
|:---------------------|-------:|---------:|--------:|---------:|
| (189.114, 820.492]   |    938 |     1.23 |    7.13 |    -0.08 |
| (820.492, 1119.311]  |    938 |     1.15 |   11.15 |    -0.07 |
| (1119.311, 1409.852] |    938 |     1.15 |   14.56 |    -0.06 |
| (1409.852, 1718.414] |    938 |     1.19 |   18.67 |    -0.01 |
| (1718.414, 2044.345] |    938 |     1.24 |   23.28 |    -0.05 |
| (2044.345, 2417.04]  |    937 |     1.2  |   26.62 |    -0.04 |
| (2417.04, 2954.067]  |    938 |     1.21 |   32.41 |    -0.15 |
| (2954.067, 3682.891] |    938 |     1.19 |   39.59 |    -0.04 |
| (3682.891, 4383.32]  |    938 |     1.14 |   46.06 |    -0.11 |
| (4383.32, 7130.547]  |    938 |     1.17 |   59.05 |    -0.16 |

## C. Daily residual whiteness and holiday checks (full data, 5-fold OOF)

Std of daily mean residual: 0.122% (expected if loads were independent: 0.119%; per-load OOF std 1.484%). Lag-1 autocorrelation: +0.18.

| holiday          |   day_% |   +-3 days_% |
|:-----------------|--------:|-------------:|
| New Year 01-01   |   0.001 |        0.011 |
| MLK 01-20        |   0.006 |       -0.061 |
| Presidents 02-17 |   0.014 |       -0.008 |
| Memorial 05-26   |   0.066 |       -0.051 |
| Juneteenth 06-19 |   0.076 |        0.011 |
| July 4           |  -0.214 |       -0.151 |
| Labor Day 09-01  |   0.004 |       -0.009 |
| Columbus 10-13   |   0.01  |        0.077 |

Days with |z| > 3: 1 of 304.

## D. quote_signal target-leakage audit (monthly)

| month           |   corr(qs, rpm) |   slope_on_rpm |   corr(qs, log_dist) |   qs_std |
|:----------------|----------------:|---------------:|---------------------:|---------:|
| 2025-01 (train) |          0.9962 |          1     |              -0.8204 |   0.2499 |
| 2025-02 (train) |          0.9961 |          0.999 |              -0.8143 |   0.2502 |
| 2025-03 (train) |          0.9967 |          1.001 |              -0.7943 |   0.2725 |
| 2025-04 (train) |         -0.9932 |         -1.002 |               0.8078 |   0.2594 |
| 2025-05 (train) |         -0.9938 |         -1     |               0.824  |   0.2653 |
| 2025-06 (train) |          0.997  |          0.999 |              -0.7975 |   0.2888 |
| 2025-07 (train) |         -0.9937 |         -0.999 |               0.8077 |   0.265  |
| 2025-08 (train) |         -0.0204 |         -0.017 |               0.017  |   0.223  |
| 2025-09 (train) |          0.9969 |          1     |              -0.8031 |   0.2805 |
| 2025-10 (train) |         -0.9938 |         -0.997 |               0.8214 |   0.2692 |
| 2025-11 (val)   |        nan      |        nan     |               0.009  |   0.2203 |
| 2025-12 (val)   |        nan      |        nan     |               0.0125 |   0.2193 |

## E. Directed lane random effect & variance decomposition

- Within-lane load noise sigma_eps: **1.420%** (MAPE floor if this noise is Gaussian: **1.133%**)
- Directed lane random effect sigma_lane: **1.005%** (Empirical Bayes shrinkage lambda = 1.99)
- Reverse-direction correlation corr(A->B, B->A) (n>=10, 1818 lanes): **+0.004** (directed effects are independent)
- Temporal stability corr(Jan-May, Jun-Oct) (1333 lanes): **+0.808**
- Cross-equipment stability corr(Dry Van, Flatbed/Reefer) (1243 lanes): **+0.804**

## F. Quarter-end surge consistency across Q1, Q2, Q3

| equipment   |   Q1 |   Q2 |   Q3 |   Model Peak (d=0) |
|:------------|-----:|-----:|-----:|-------------------:|
| Dry Van     | 2.42 | 2.34 | 2.14 |               2.68 |
| Flatbed     | 7.46 | 7.26 | 7.36 |               8.74 |
| Reefer      | 4.66 | 4.82 | 4.45 |               5.49 |

## G. Outlier threshold sensitivity

|   factor |   flagged |
|---------:|----------:|
|      1.3 |       679 |
|      1.5 |       677 |
|      1.8 |       677 |
|      2   |       677 |

## H. Monotonicity and out-of-hull extrapolation (Laredo)

|    | equipment   | feature      | strictly_increasing   |   min_step_$ |
|---:|:------------|:-------------|:----------------------|-------------:|
|  0 | Dry Van     | market_index | True                  |       1.3542 |
|  1 | Dry Van     | weight       | True                  |       0.1072 |
|  2 | Dry Van     | distance     | True                  |     139.059  |
|  3 | Flatbed     | market_index | True                  |       7.1437 |
|  4 | Flatbed     | weight       | True                  |       0.4841 |
|  5 | Flatbed     | distance     | True                  |     148.42   |
|  6 | Reefer      | market_index | True                  |       1.4478 |
|  7 | Reefer      | weight       | True                  |       0.1191 |
|  8 | Reefer      | distance     | True                  |     145.903  |

Laredo validation loads (n=195, lat=25.50 outside train lat min 28.36): predicted RPM median $2.16/mi vs overall validation median $2.20/mi.

## I. Noise floor vs time-based CV

- Estimated noise floor for known lanes (Gaussian noise, sigma_eps=1.42%): **1.133% MAPE**
- Random 5-fold OOF (same days in train & test): **1.180% MAPE**
- Strict time-based Fold 3 (Sep-Oct holdout): **1.187% MAPE**
