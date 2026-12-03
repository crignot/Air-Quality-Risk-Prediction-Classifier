<!-- SF ablation is evaluated on the rolling-origin OOF backtest because the 2023-24 holdout has only ~1 USG+ day (degenerate). Metrics (with bootstrap CIs) and event hit rates live in fire_impact.csv / fire_impact.md. -->

| feature_set   |   n_features |   alert_f1 |   alert_recall |   pr_auc |   marginal_f1 |
|:--------------|-------------:|-----------:|---------------:|---------:|--------------:|
| pm25_only     |           22 |      0.354 |          0.667 |    0.193 |         0.354 |
| +copollutants |           54 |      0.448 |          0.619 |    0.196 |         0.094 |
| +weather      |           70 |      0.413 |          0.619 |    0.179 |        -0.036 |
| +fire         |           86 |      0.326 |          0.667 |    0.159 |        -0.087 |