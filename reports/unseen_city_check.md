# Unseen-city check (Sep-Oct fold, 8 cities removed from training, 5 seeds)

|                                |   rows |    MAE |   MAPE_% |   bias_% |
|:-------------------------------|-------:|-------:|---------:|---------:|
| ('gam_final', 'seen cities')   |   7310 | 27.244 |    1.189 |   -0.091 |
| ('gam_final', 'unseen city')   |   2069 | 35.032 |    1.377 |   -0.121 |
| ('lgbm_legacy', 'seen cities') |   7310 | 39.415 |    1.646 |   -1.112 |
| ('lgbm_legacy', 'unseen city') |   2069 | 48.817 |    1.875 |   -1.179 |
