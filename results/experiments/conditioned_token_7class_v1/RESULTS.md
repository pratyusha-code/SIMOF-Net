# Seven-class conditioned token SIMOF-Net

Protocol: egoEMOTION Session B, seven shared emotion classes, five held-out-subject folds, five seeds, and unlabeled per-subject Session-A reference prototypes. Both variants use identical folds and all nine sensor-family descriptors.

| Input configuration | Token model | Accuracy (%) | Macro-F1 (%) |
|---|---|---:|---:|
| Wearable | Unconditioned SIMOF-Net | 19.10 +/- 1.42 | 14.85 +/- 0.76 |
| Wearable | SIMOF-Net + personal reference | 19.06 +/- 1.04 | 15.58 +/- 1.48 |
| Egocentric | Unconditioned SIMOF-Net | 23.80 +/- 1.69 | 20.80 +/- 1.39 |
| Egocentric | SIMOF-Net + personal reference | 23.00 +/- 2.23 | 20.25 +/- 1.58 |
| All modalities | Unconditioned SIMOF-Net | 23.49 +/- 2.24 | 20.86 +/- 2.28 |
| All modalities | SIMOF-Net + personal reference | 23.63 +/- 1.72 | 21.05 +/- 2.03 |

Conditioning improves wearable macro-F1 by 0.73 points and all-modalities
macro-F1 by 0.19 points, but decreases egocentric macro-F1 by 0.55 points. It
does not reproduce the 31.00% macro-F1 of the separate conditioned descriptor
MLP.
