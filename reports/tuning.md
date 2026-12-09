# Regularization & sensitivity sweep (mean clean MAPE over 3 time folds)

| candidate                            |   mean_MAPE_% |   mean_MAE_$ |   fold1 |   fold2 |   fold3 |   fit_3folds_s |
|:-------------------------------------|--------------:|-------------:|--------:|--------:|--------:|---------------:|
| qe_window_days=35                    |        1.1854 |        27.74 |  1.1941 |  1.1763 |  1.1859 |           0.75 |
| alpha=100.0                          |        1.1862 |        27.76 |  1.1963 |  1.1758 |  1.1865 |           0.77 |
| n_dist_knots=12                      |        1.1862 |        27.77 |  1.1966 |  1.1755 |  1.1865 |           0.77 |
| default (alpha=10, knots=10, qe=40d) |        1.1863 |        27.77 |  1.1966 |  1.1757 |  1.1866 |           0.8  |
| alpha=30.0                           |        1.1863 |        27.77 |  1.1966 |  1.1757 |  1.1866 |           0.75 |
| alpha=3.0                            |        1.1863 |        27.77 |  1.1967 |  1.1757 |  1.1866 |           0.74 |
| alpha=1.0                            |        1.1863 |        27.77 |  1.1967 |  1.1757 |  1.1865 |           0.74 |
| jump_thresh=0.03                     |        1.1863 |        27.77 |  1.1966 |  1.1757 |  1.1866 |           0.75 |
| eb_iters=2                           |        1.1863 |        27.77 |  1.1965 |  1.1757 |  1.1866 |           0.57 |
| jump_thresh=0.06                     |        1.1863 |        27.77 |  1.1966 |  1.1757 |  1.1866 |           0.75 |
| eb_iters=6                           |        1.1863 |        27.77 |  1.1967 |  1.1757 |  1.1866 |           0.95 |
| n_dist_knots=8                       |        1.1864 |        27.78 |  1.1966 |  1.1759 |  1.1867 |           0.72 |
| qe_window_days=45                    |        1.1866 |        27.78 |  1.1976 |  1.1756 |  1.1867 |           0.76 |
| + lgbm_residual                      |        1.1871 |        27.8  |  1.1978 |  1.1769 |  1.1868 |           2.26 |

Best setting: **qe_window_days=35** (1.1854%) vs default (1.1863%). Performance is flat across a 100x regularization range (1.185%–1.187%) and adding a LightGBM residual stage adds <0.001%, confirming the compact smooth GAM + EB lane specification captures virtually all recoverable signal without overfitting.
