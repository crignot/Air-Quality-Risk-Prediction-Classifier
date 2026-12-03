| region       | eval        | model       | features           |   n_features |   alert_f1 |   f1_lo |   f1_hi |   alert_recall |   alert_precision |   pr_auc |   n_pos |
|:-------------|:------------|:------------|:-------------------|-------------:|-----------:|--------:|--------:|---------------:|------------------:|---------:|--------:|
| Beijing      | holdout     | gb          | no_fire (all)      |           78 |      0.9   |   0.874 |   0.927 |          0.903 |             0.896 |    0.969 |     248 |
| Beijing      | holdout     | gb          | no_fire minus fc_  |           70 |      0.866 |   0.832 |   0.898 |          0.887 |             0.846 |    0.919 |     248 |
| Beijing      | holdout     | logreg      | no_fire (all)      |           78 |      0.895 |   0.87  |   0.923 |          0.863 |             0.93  |    0.965 |     248 |
| Beijing      | holdout     | logreg      | no_fire minus fc_  |           70 |      0.847 |   0.81  |   0.879 |          0.815 |             0.882 |    0.873 |     248 |
| Beijing      | holdout     | persistence | today's alert      |            0 |      0.793 |   0.752 |   0.831 |          0.794 |             0.791 |  nan     |     248 |
| SanFrancisco | rolling OOF | gb          | +weather (all)     |           70 |    nan     | nan     | nan     |        nan     |           nan     |    0.179 |      21 |
| SanFrancisco | rolling OOF | gb          | +weather minus fc_ |           62 |    nan     | nan     | nan     |        nan     |           nan     |    0.192 |      21 |