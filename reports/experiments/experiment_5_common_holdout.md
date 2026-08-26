# Experiment 5: common 2022–2025 holdout

| Metric | Train 2001–2019 | Train 2001–2021 | Change | Winner |
|---|---:|---:|---:|---|
| Cost MAE | 30.646 | 27.625 | 9.8577% | 2001_2021 |
| Delay MAE | 577.924 | 541.159 | 6.3616% | 2001_2021 |
| Cost RMSE | 64.417 | 59.974 |  |  |
| Delay RMSE | 801.778 | 749.874 |  |  |
| Cost R² | 0.2758 | 0.3722 |  |  |
| Delay R² | 0.4178 | 0.4907 |  |  |
| Risk macro F1 | 0.4393 | 0.4419 | 0.5919% | 2001_2021 |
| Early cost MAE | 38.075 | 36.001 | 5.4471% | 2001_2021 |
| Early delay MAE | 590.412 | 527.212 | 10.7044% | 2001_2021 |
| Mid cost MAE | 36.237 | 31.354 | 13.4752% | 2001_2021 |
| Mid delay MAE | 536.801 | 549.337 | -2.3353% | 2001_2019 |
| Balanced cost MAE | 33.7573 | 30.8185 | 8.7057% | 2001_2021 |
| Balanced delay MAE | 574.7965 | 539.963 | 6.0601% | 2001_2021 |

## Method

The official PAIMANA monthly lifecycle dataset was built once. Both models evaluate the same fixed 2022–2025 cohort; algorithm selection uses only each training window’s latest-year internal temporal validation.

- Train A (2001–2019): 1348 projects, 16169 snapshots.
- Train B (2001–2021): 1578 projects, 19946 snapshots.
- Common holdout: 728 projects, 11546 snapshots; fingerprint `f2caf416943035651051d0fe86106866697df133dff8d0e96eb9e565f9fff893`.
- Feature audit: 25 features for A and 25 for B; contracts are identical.
- Selected algorithms: A cost/delay = extra_trees/extra_trees; B cost/delay = extra_trees/extra_trees.
- Safety: project groups are disjoint; direct fields are same-snapshot, trajectories use current/earlier snapshots, and historical priors require completion before the predicted snapshot.

## Recommendation

**Verdict:** `2001_2021`. Adding 2020–2021 data improves both primary MAEs and early-warning MAEs, although mid-stage delay MAE regresses. This is an evaluation result only; it does not replace or promote the production model.
