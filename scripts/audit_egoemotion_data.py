#!/usr/bin/env python3
from pathlib import Path

import numpy as np


ROOT = Path("/path/to/work_dir/egoemotion_table8_9/preprocessed/egoEMOTION")
FILES = {
    "ecg": "ecg_features_sessionA_all.npy",
    "eda": "eda_features_sessionA_all.npy",
    "rr": "rr_features_sessionA_all.npy",
    "ppg_nose": "ppg_nose_features_sessionA_all.npy",
    "imu_right": "imu_right_features_sessionA_all.npy",
    "pupils": "pupils_features_sessionA_all.npy",
    "intensity": "intensity_features_sessionA_all.npy",
    "gaze": "gaze_features_sessionA_all.npy",
    "lbptop": "lbptop_features_sessionA_all.npy",
}


def main():
    subjects = sorted(p for p in ROOT.iterdir() if p.is_dir() and p.name.isdigit())
    print(f"subjects={len(subjects)}")
    print("modality,available,shape_variants,features,n_values,nan,inf,nan_pct,constant_features")

    for modality, filename in FILES.items():
        arrays = []
        shapes = {}
        missing = []
        for subject in subjects:
            path = subject / filename
            if not path.exists():
                missing.append(subject.name)
                continue
            x = np.asarray(np.load(path, allow_pickle=True), dtype=np.float64)
            if x.ndim != 2:
                x = x.reshape(9, -1)
            arrays.append(x)
            shapes[str(tuple(x.shape))] = shapes.get(str(tuple(x.shape)), 0) + 1

        if not arrays:
            print(f"{modality},0,none,0,0,0,0,0,0")
            continue

        x = np.vstack(arrays)
        nan = int(np.isnan(x).sum())
        inf = int(np.isinf(x).sum())
        finite = np.where(np.isfinite(x), x, np.nan)
        variances = np.nanvar(finite, axis=0)
        constants = int(np.sum(np.isfinite(variances) & (variances < 1e-12)))
        print(
            f"{modality},{len(arrays)},{shapes},{x.shape[1]},{x.size},"
            f"{nan},{inf},{100 * nan / x.size:.4f},{constants}"
        )
        if missing:
            print(f"  missing_subjects={','.join(missing)}")

    print(f"samples_per_subject=9")
    print(f"total_samples_if_complete={len(subjects) * 9}")
    print("class_counts=" + ",".join([str(len(subjects))] * 9))


if __name__ == "__main__":
    main()
