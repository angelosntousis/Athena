# Task 2 results

All values below use constrained A/B scoring and the same truncation for baseline and adaptation.

| Model | Method | Folds | Accuracy mean ± fold SD | Paired accuracy gain | Macro F1 |
|---|---|---|---|---|---|
| 0.8b | lora | 5/5 complete | 93.48% ± 0.48 pp | +2.64 pp | 0.9348 |
| 2b | lora | 5/5 complete | 95.09% ± 0.51 pp | +8.48 pp | 0.9509 |

| Model | Method | Training seconds/fold | Peak training memory (GiB) |
|---|---|---:|---:|
| 0.8b | lora | 343.6 | 1.93 |
| 2b | lora | 340.3 | 4.33 |

## Exploratory hyperparameter trials

Status: complete.
These use one inner validation split, 32 updates, and one seed. They do not select the reported CV settings.

| Rank | Learning rate | Inner macro F1 | Train seconds | Peak GiB |
|---|---|---|---|---|
| 16 | 0.0001 | 0.9177 | 109.8 | 2.01 |
| 8 | 0.0001 | 0.9217 | 108.3 | 1.93 |
| 8 | 5e-05 | 0.9178 | 107.2 | 1.93 |

Fold SD is descriptive: training sets overlap, so the five folds are not five independent replications.
Task 1's prompt was selected on these training-fold data. Treat these as internal comparisons, not untouched-test estimates.
Task 1's free-generation numbers use a different scoring/truncation procedure and are not directly interchangeable.
Two model sizes support a size comparison, not a fitted scaling law. Short fixed-update runs do not establish convergence.
