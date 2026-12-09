# Time-based CV results

Mean over 3 expanding-window folds (2-month horizon).
`clean` = test rows that are not label outliers; `all` = every test row.

|                                            |     MAE |    RMSE |   MAPE_% |   MedAPE_% |   bias_% |
|:-------------------------------------------|--------:|--------:|---------:|-----------:|---------:|
| ('all', 'gam_final')                       |  80.921 | 619.781 |    3.548 |      1.019 |   -1.429 |
| ('all', 'gam_with_quote_signal')           |  80.9   | 619.741 |    3.548 |      1.019 |   -1.416 |
| ('all', 'gam_with_lgbm_residual')          |  80.954 | 619.793 |    3.549 |      1.021 |   -1.43  |
| ('all', 'gam_no_geo')                      |  81.386 | 619.77  |    3.567 |      1.031 |   -1.429 |
| ('all', 'lgbm_upgraded')                   |  83.586 | 620.351 |    3.663 |      1.132 |   -1.572 |
| ('all', 'gam_no_lane_eb')                  |  85.301 | 620.456 |    3.737 |      1.198 |   -1.427 |
| ('all', 'gam_no_mi_shock')                 |  86.362 | 619.424 |    3.8   |      1.241 |   -0.916 |
| ('all', 'gam_no_outlier_removal')          |  89.183 | 620.712 |    3.923 |      1.301 |   -1.145 |
| ('all', 'lgbm_legacy_with_quote_signal')   |  99.433 | 621.93  |    4.321 |      1.558 |   -1.165 |
| ('all', 'lgbm_legacy_no_quote_signal')     | 102.662 | 621.845 |    4.488 |      1.862 |   -1.053 |
| ('all', 'gam_no_quarter_end')              | 121.544 | 624.665 |    5.33  |      2.865 |    0.175 |
| ('all', 'gam_no_trend')                    | 136.298 | 633.047 |    5.786 |      3.579 |   -4.803 |
| ('all', 'linear_ridge')                    | 136.461 | 634.437 |    5.881 |      3.384 |   -4.493 |
| ('all', 'baseline_rate_per_mile')          | 133.384 | 629.447 |    6.048 |      3.203 |   -1.612 |
| ('all', 'gam_no_market_index')             | 197.804 | 637.091 |    8.637 |      6.359 |    4.793 |
| ('clean', 'gam_final')                     |  27.773 |  40.161 |    1.186 |      1.001 |   -0.096 |
| ('clean', 'gam_with_quote_signal')         |  27.753 |  40.122 |    1.186 |      1     |   -0.083 |
| ('clean', 'gam_with_lgbm_residual')        |  27.804 |  40.237 |    1.187 |      1.003 |   -0.097 |
| ('clean', 'gam_no_geo')                    |  28.246 |  40.863 |    1.206 |      1.015 |   -0.096 |
| ('clean', 'lgbm_upgraded')                 |  30.482 |  43.941 |    1.31  |      1.114 |   -0.24  |
| ('clean', 'gam_no_lane_eb')                |  32.201 |  46.681 |    1.378 |      1.178 |   -0.093 |
| ('clean', 'gam_no_mi_shock')               |  33.309 |  47.552 |    1.432 |      1.222 |    0.424 |
| ('clean', 'gam_no_outlier_removal')        |  36.122 |  53.034 |    1.558 |      1.279 |    0.193 |
| ('clean', 'lgbm_legacy_with_quote_signal') |  46.588 |  71.996 |    1.977 |      1.531 |    0.174 |
| ('clean', 'lgbm_legacy_no_quote_signal')   |  49.854 |  72.812 |    2.129 |      1.831 |    0.284 |
| ('clean', 'gam_no_quarter_end')            |  69.018 |  95.301 |    2.952 |      2.829 |    1.527 |
| ('clean', 'gam_no_trend')                  |  83.902 | 107.269 |    3.541 |      3.547 |   -3.515 |
| ('clean', 'linear_ridge')                  |  84.041 | 114.55  |    3.627 |      3.342 |   -3.202 |
| ('clean', 'baseline_rate_per_mile')        |  80.911 | 110.726 |    3.723 |      3.151 |   -0.284 |
| ('clean', 'gam_no_market_index')           | 146.452 | 185.585 |    6.204 |      6.301 |    6.211 |

## Fold 3 only (train Jan-Aug, test Sep-Oct)

|                                            |     MAE |    RMSE |   MAPE_% |   bias_% |
|:-------------------------------------------|--------:|--------:|---------:|---------:|
| ('clean', 'baseline_rate_per_mile')        |  79.385 | 107.716 |    3.665 |   -0.66  |
| ('all', 'baseline_rate_per_mile')          | 135.055 | 638.188 |    6.179 |   -2.052 |
| ('clean', 'linear_ridge')                  | 103.286 | 136.263 |    4.419 |   -4.287 |
| ('all', 'linear_ridge')                    | 158.462 | 648.374 |    6.812 |   -5.634 |
| ('clean', 'lgbm_legacy_with_quote_signal') |  40.347 |  62.677 |    1.647 |   -1.136 |
| ('all', 'lgbm_legacy_with_quote_signal')   |  96.363 | 631.295 |    4.159 |   -2.527 |
| ('clean', 'lgbm_legacy_no_quote_signal')   |  46.38  |  71.519 |    1.936 |   -1.41  |
| ('all', 'lgbm_legacy_no_quote_signal')     | 102.302 | 632.46  |    4.438 |   -2.796 |
| ('clean', 'lgbm_upgraded')                 |  30.669 |  44.284 |    1.317 |   -0.216 |
| ('all', 'lgbm_upgraded')                   |  86.852 | 628.917 |    3.852 |   -1.622 |
| ('clean', 'gam_final')                     |  27.853 |  40.354 |    1.187 |   -0.093 |
| ('all', 'gam_final')                       |  84.057 | 628.024 |    3.729 |   -1.498 |
| ('clean', 'gam_with_lgbm_residual')        |  27.859 |  40.378 |    1.187 |   -0.094 |
| ('all', 'gam_with_lgbm_residual')          |  84.065 | 628.033 |    3.729 |   -1.5   |
| ('clean', 'gam_no_lane_eb')                |  32.4   |  47.082 |    1.388 |   -0.092 |
| ('all', 'gam_no_lane_eb')                  |  88.588 | 629.236 |    3.93  |   -1.5   |
| ('clean', 'gam_no_mi_shock')               |  31.539 |  45.495 |    1.332 |   -0.53  |
| ('all', 'gam_no_mi_shock')                 |  87.676 | 629.023 |    3.857 |   -1.931 |
| ('clean', 'gam_no_quarter_end')            |  41.164 |  64.624 |    1.718 |   -0.951 |
| ('all', 'gam_no_quarter_end')              |  97.154 | 630.817 |    4.236 |   -2.342 |
| ('clean', 'gam_no_trend')                  |  89.705 | 113.546 |    3.765 |   -3.786 |
| ('all', 'gam_no_trend')                    | 145.004 | 642.681 |    6.169 |   -5.141 |
| ('clean', 'gam_no_outlier_removal')        |  34.651 |  50.359 |    1.495 |    0.222 |
| ('all', 'gam_no_outlier_removal')          |  90.804 | 628.995 |    4.044 |   -1.19  |
| ('clean', 'gam_no_market_index')           | 110.177 | 143.624 |    4.598 |    4.64  |
| ('all', 'gam_no_market_index')             | 165.096 | 635.994 |    7.203 |    3.165 |
| ('clean', 'gam_no_geo')                    |  28.214 |  40.877 |    1.202 |   -0.094 |
| ('all', 'gam_no_geo')                      |  84.41  | 627.952 |    3.744 |   -1.499 |
| ('clean', 'gam_with_quote_signal')         |  27.815 |  40.311 |    1.186 |   -0.091 |
| ('all', 'gam_with_quote_signal')           |  84.019 | 628.004 |    3.728 |   -1.497 |

## Stress slices (clean test rows)

* `Aug_noise_qs`: August (folds 1 & 2) — the only training month where `quote_signal` is pure random noise, mirroring `validation.csv`.
* `Sep_quarter_end`: September (folds 2 & 3) — quarter-end surge month, mirroring December in `validation.csv`.

|                                                      |   MAPE_% |     MAE |   bias_% |
|:-----------------------------------------------------|---------:|--------:|---------:|
| ('Aug_noise_qs', 'gam_with_quote_signal')            |    1.175 |  27.049 |   -0.128 |
| ('Aug_noise_qs', 'gam_final')                        |    1.176 |  27.089 |   -0.158 |
| ('Aug_noise_qs', 'gam_with_lgbm_residual')           |    1.177 |  27.136 |   -0.163 |
| ('Aug_noise_qs', 'gam_no_geo')                       |    1.199 |  27.666 |   -0.154 |
| ('Aug_noise_qs', 'lgbm_upgraded')                    |    1.29  |  29.575 |   -0.269 |
| ('Aug_noise_qs', 'gam_no_lane_eb')                   |    1.364 |  31.533 |   -0.155 |
| ('Aug_noise_qs', 'gam_no_outlier_removal')           |    1.55  |  35.454 |    0.046 |
| ('Aug_noise_qs', 'gam_no_mi_shock')                  |    1.627 |  37.109 |    1.217 |
| ('Aug_noise_qs', 'lgbm_legacy_no_quote_signal')      |    2.342 |  53.383 |    1.994 |
| ('Aug_noise_qs', 'linear_ridge')                     |    2.71  |  60.631 |   -2.207 |
| ('Aug_noise_qs', 'lgbm_legacy_with_quote_signal')    |    2.875 |  65.3   |    1.345 |
| ('Aug_noise_qs', 'baseline_rate_per_mile')           |    3.659 |  77.544 |    1.178 |
| ('Aug_noise_qs', 'gam_no_trend')                     |    3.784 |  88.21  |   -3.807 |
| ('Aug_noise_qs', 'gam_no_quarter_end')               |    4.49  | 103.486 |    4.3   |
| ('Aug_noise_qs', 'gam_no_market_index')              |    7.732 | 180.289 |    7.796 |
| ('Sep_quarter_end', 'gam_with_quote_signal')         |    1.178 |  27.787 |    0.004 |
| ('Sep_quarter_end', 'gam_final')                     |    1.182 |  27.877 |    0.013 |
| ('Sep_quarter_end', 'gam_with_lgbm_residual')        |    1.184 |  27.904 |    0.011 |
| ('Sep_quarter_end', 'gam_no_geo')                    |    1.198 |  28.253 |    0.01  |
| ('Sep_quarter_end', 'gam_no_mi_shock')               |    1.234 |  28.972 |    0.268 |
| ('Sep_quarter_end', 'lgbm_upgraded')                 |    1.308 |  30.565 |   -0.029 |
| ('Sep_quarter_end', 'gam_no_lane_eb')                |    1.372 |  32.042 |    0.036 |
| ('Sep_quarter_end', 'lgbm_legacy_with_quote_signal') |    1.55  |  38.795 |   -0.65  |
| ('Sep_quarter_end', 'gam_no_outlier_removal')        |    1.611 |  37.528 |    0.604 |
| ('Sep_quarter_end', 'gam_no_quarter_end')            |    1.983 |  48.105 |   -1.402 |
| ('Sep_quarter_end', 'lgbm_legacy_no_quote_signal')   |    2.172 |  52.905 |   -1.617 |
| ('Sep_quarter_end', 'gam_no_trend')                  |    3.627 |  87.197 |   -3.657 |
| ('Sep_quarter_end', 'baseline_rate_per_mile')        |    3.666 |  80.307 |   -0.474 |
| ('Sep_quarter_end', 'linear_ridge')                  |    5.132 | 121.227 |   -5.039 |
| ('Sep_quarter_end', 'gam_no_market_index')           |    7.224 | 173.886 |    7.32  |
