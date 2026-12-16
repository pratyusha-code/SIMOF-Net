# egoEMOTION nine-class subject-disjoint evaluation

## Protocol

- Models: matched token-Transformer control (`fusion`) and complete SIMOF-Net (`simof_complete`).
- Label space: nine discrete emotion classes for every run.
- Evaluation: five outer subject-disjoint folds, with subject-disjoint validation inside each training fold.
- Seeds: 7, 21, 42, 84, and 123.
- Aggregation: metrics are first averaged over the five folds for each seed, then reported as mean and sample standard deviation over the five seed averages.
- Metrics: test accuracy and test macro-F1.

## Aggregate test results

| Configuration | Accuracy (%) | Macro-F1 (%) |
|---|---:|---:|
| Matched token-Transformer control | 12.99 +/- 1.72 | 9.75 +/- 2.08 |
| Complete SIMOF-Net | 12.33 +/- 1.06 | 9.08 +/- 1.12 |

Complete SIMOF-Net differs from the matched control by -0.66 percentage points in accuracy and -0.67 percentage points in macro-F1. These results must not be identified with the earlier seven-class subject-conditioned descriptor MLP result.

## Per-seed test results

| Configuration | Seed | Accuracy (%) | Macro-F1 (%) |
|---|---:|---:|---:|
| Matched token-Transformer control | 7 | 14.05 | 10.96 |
| Matched token-Transformer control | 21 | 15.20 | 12.48 |
| Matched token-Transformer control | 42 | 10.67 | 6.99 |
| Matched token-Transformer control | 84 | 12.34 | 9.37 |
| Matched token-Transformer control | 123 | 12.70 | 8.95 |
| Complete SIMOF-Net | 7 | 11.98 | 8.41 |
| Complete SIMOF-Net | 21 | 14.13 | 11.02 |
| Complete SIMOF-Net | 42 | 12.38 | 9.03 |
| Complete SIMOF-Net | 84 | 11.43 | 8.55 |
| Complete SIMOF-Net | 123 | 11.75 | 8.39 |

The subdirectories retain the checkpoint, training history, test predictions, and summary for each seed-fold run.
