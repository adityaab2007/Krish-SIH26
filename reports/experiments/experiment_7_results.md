# Experiment 7 results

| Training | Production cost MAE | Experiment cost MAE | Cost improvement | Production MAPE | Experiment MAPE | Verdict |
|---|---:|---:|---:|---:|---:|---|
| 2001-2019 | 30.437 | 29.133 | 4.2843% | 174.748% | 162.108% | IMPROVED |
| 2001-2021 | 27.763 | 27.271 | 1.7721% | 148.177% | 132.836% | IMPROVED |

Overall verdict: **REGRESSION / DO NOT PROMOTE**

Production model artifacts are not written by this runner.

The cost-MAE improvement is positive in both windows, but the 2001–2021
project bootstrap interval crosses zero and the 2001–2019 early lifecycle
stage regresses. The conservative promotion rule therefore rejects promotion.
Both runs used the same 2022–2025 holdout fingerprint:
`d58a55e34e1c6755e63aefc4b86ff8324d27aeff5d02b287ef07ad2785a4eb4c`.
