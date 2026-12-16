# egoEMOTION modality-specific complete SIMOF-Net results

All configurations use nine emotion classes, five outer subject-disjoint folds,
subject-disjoint inner validation, and seeds 7, 21, 42, 84, and 123. Metrics
are averaged across folds within each seed and reported as mean and sample
standard deviation across the five seed averages.

| Configuration | Input tokens | Accuracy (%) | Macro-F1 (%) |
|---|---|---:|---:|
| Wearable | ECG, EDA, respiration rate | 10.97 +/- 1.77 | 7.28 +/- 0.72 |
| Egocentric | pupils, intensity, gaze, LBP-TOP, nose PPG, right IMU | 14.17 +/- 0.31 | 10.29 +/- 0.49 |
| All modalities | all nine sensor-family tokens | 13.65 +/- 0.85 | 10.12 +/- 0.95 |

The three rows use the same descriptor-token SIMOF-Net implementation and the
same partitions. They replace neither the published egoEMOTION rows nor the
earlier seven-class conditioned descriptor-MLP results, which use different
models/protocols.
