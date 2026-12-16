#!/usr/bin/env python3
"""
02_audit_cached_faces.py

Audit cached webcam face windows:
  - subject / emotion / window counts
  - corrupt .npy files
  - wrong shapes / dtypes
  - nearly constant windows
  - per-subject summary
  - optional contact-sheet PNGs for rapid visual inspection

Expected cache:
  ROOT/subject_005/video_Amused/*.npy
  each npy: (3,T,H,W), uint8
"""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--cache-root",
        type=Path,
        default=Path(
            "/path/to/work_dir/Research_Experiments_Codes-EgoEmotion/"
            "experiment1_codes/exp2_webcam_i3d/cached_face_windows"
        ),
    )
    p.add_argument("--expected-t", type=int, default=16)
    p.add_argument("--expected-size", type=int, default=112)
    p.add_argument("--sample-visuals", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--report-dir", type=Path, default=None)
    return p.parse_args()


def make_contact_sheet(path: Path, out_png: Path, n_show: int = 8):
    x = np.load(path)
    assert x.ndim == 4 and x.shape[0] == 3
    t = x.shape[1]
    ids = np.linspace(0, t - 1, min(n_show, t)).astype(int)

    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    axes = axes.ravel()
    for ax in axes:
        ax.axis("off")

    for ax, ti in zip(axes, ids):
        frame = x[:, ti].transpose(1, 2, 0)
        ax.imshow(frame)
        ax.set_title(f"t={ti}")
        ax.axis("off")

    fig.suptitle(str(path.relative_to(path.parents[2])))
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    report_dir = args.report_dir or (args.cache_root / "_audit")
    report_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(args.cache_root.glob("subject_*/video_*/*.npy"))
    if not files:
        raise FileNotFoundError(f"No cached npy files found under {args.cache_root}")

    shape_counts = Counter()
    dtype_counts = Counter()
    subject_counts = Counter()
    emotion_counts = Counter()
    subject_emotion_counts = Counter()

    corrupt: List[str] = []
    wrong_shape: List[str] = []
    wrong_dtype: List[str] = []
    low_variance: List[str] = []

    rows = []

    for path in tqdm(files, desc="Auditing"):
        subject = path.parents[1].name
        emotion = path.parent.name
        subject_counts[subject] += 1
        emotion_counts[emotion] += 1
        subject_emotion_counts[(subject, emotion)] += 1

        status = "ok"
        try:
            x = np.load(path, mmap_mode="r")
            shape = tuple(x.shape)
            dtype = str(x.dtype)
            shape_counts[shape] += 1
            dtype_counts[dtype] += 1

            expected = (3, args.expected_t, args.expected_size, args.expected_size)
            if shape != expected:
                wrong_shape.append(str(path))
                status = "wrong_shape"
            if dtype != "uint8":
                wrong_dtype.append(str(path))
                status = status + "|wrong_dtype" if status != "ok" else "wrong_dtype"

            # Cheap quality signal. Constant/near-constant crops often indicate broken cache.
            # Sample a few temporal slices to avoid loading huge arrays unnecessarily.
            arr = np.asarray(x)
            std = float(arr.std())
            if std < 3.0:
                low_variance.append(str(path))
                status = status + "|low_variance" if status != "ok" else "low_variance"

            rows.append({
                "path": str(path),
                "subject": subject,
                "emotion": emotion,
                "shape": str(shape),
                "dtype": dtype,
                "std": std,
                "status": status,
            })
        except Exception as e:
            corrupt.append(f"{path}\t{type(e).__name__}: {e}")
            rows.append({
                "path": str(path),
                "subject": subject,
                "emotion": emotion,
                "shape": "",
                "dtype": "",
                "std": "",
                "status": "corrupt",
            })

    # CSV per file
    with (report_dir / "audit_files.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    # CSV counts per subject/emotion
    with (report_dir / "counts_subject_emotion.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", "emotion", "n_windows"])
        for (s, e), n in sorted(subject_emotion_counts.items()):
            w.writerow([s, e, n])

    summary = {
        "cache_root": str(args.cache_root),
        "total_npy": len(files),
        "subjects_found": len(subject_counts),
        "subject_counts": dict(sorted(subject_counts.items())),
        "emotion_counts": dict(sorted(emotion_counts.items())),
        "shape_counts": {str(k): v for k, v in shape_counts.items()},
        "dtype_counts": dict(dtype_counts),
        "corrupt_count": len(corrupt),
        "wrong_shape_count": len(wrong_shape),
        "wrong_dtype_count": len(wrong_dtype),
        "low_variance_count": len(low_variance),
    }

    with (report_dir / "audit_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    for name, items in [
        ("corrupt.txt", corrupt),
        ("wrong_shape.txt", wrong_shape),
        ("wrong_dtype.txt", wrong_dtype),
        ("low_variance.txt", low_variance),
    ]:
        (report_dir / name).write_text("\n".join(items))

    # Random visual samples.
    rng = random.Random(args.seed)
    good_files = [Path(r["path"]) for r in rows if r["status"] == "ok"]
    chosen = rng.sample(good_files, min(args.sample_visuals, len(good_files)))
    visual_dir = report_dir / "visual_samples"
    for i, path in enumerate(chosen):
        out = visual_dir / f"{i:02d}_{path.parents[1].name}_{path.parent.name}_{path.stem}.png"
        make_contact_sheet(path, out)

    print("\n================ CACHE AUDIT ================")
    print(f"Root              : {args.cache_root}")
    print(f"Total windows     : {len(files)}")
    print(f"Subjects found    : {len(subject_counts)}")
    print(f"Corrupt           : {len(corrupt)}")
    print(f"Wrong shape       : {len(wrong_shape)}")
    print(f"Wrong dtype       : {len(wrong_dtype)}")
    print(f"Low variance      : {len(low_variance)}")
    print(f"Shape counts      : {dict(shape_counts)}")
    print(f"Dtype counts      : {dict(dtype_counts)}")
    print(f"Report directory  : {report_dir}")
    print("=============================================")

    if corrupt or wrong_shape or wrong_dtype:
        raise SystemExit(
            "AUDIT FAILED: fix corrupt/wrong-shape/wrong-dtype files before training."
        )


if __name__ == "__main__":
    main()
