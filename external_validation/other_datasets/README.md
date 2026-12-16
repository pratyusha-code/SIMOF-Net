# SIMOF-Net external-dataset release bundles

This directory contains two self-contained experiment bundles:

- `eSEE-d/`: ocular external validation on eSEE-d v2.
- `CEAP-360VR/`: physiological, ocular and head-motion validation on CEAP-360VR.

Each bundle includes the relevant code, configuration, prepared cache,
checkpoints, predictions, histories, logs and aggregate results. Raw datasets
are not duplicated; their acquisition/location is documented in each README.

Checkpoint and cache files are tracked with Git LFS. Install Git LFS before
publishing the repository:

```bash
git lfs install
git lfs track "*.pt" "*.npz" "*.wandb"
```
