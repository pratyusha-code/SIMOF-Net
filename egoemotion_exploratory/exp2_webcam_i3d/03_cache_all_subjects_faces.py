#!/usr/bin/env python3
"""
03_cache_all_subjects_faces.py

Run 01_cache_one_subject_faces.py over every subject folder in the processed dataset.
Each subject is processed in a separate subprocess so a failure does not silently
corrupt the whole batch.

Example:
  python3 03_cache_all_subjects_faces.py
"""

import argparse
import subprocess
import sys
from pathlib import Path


DEFAULT_ADA_ROOT = Path(
    "/path/to/work_dir/Research_Experiments_Codes-EgoEmotion/"
    "experiment1_codes/data/backup_data/prepared_emotion_only_with_metadata_all_subjects"
)

DEFAULT_BBOX_ROOT = Path(
    "/path/to/work_dir/Research_Experiments_Codes-EgoEmotion/"
    "experiment1_codes/data/backup_data/webcam_face_bboxes_all_subjects"
)
DEFAULT_OUT_ROOT = Path(
    "/path/to/work_dir/Research_Experiments_Codes-EgoEmotion/"
    "experiment1_codes/exp2_webcam_i3d/cached_face_windows"
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ada-root", type=Path, default=DEFAULT_ADA_ROOT)
    p.add_argument("--bbox-root", type=Path, default=DEFAULT_BBOX_ROOT)
    p.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    p.add_argument("--subjects", nargs="*", default=None,
                   help="Optional IDs, e.g. --subjects 005 006 007")
    p.add_argument("--window-sec", type=float, default=4.0)
    p.add_argument("--stride-sec", type=float, default=2.0)
    p.add_argument("--num-frames", type=int, default=16)
    p.add_argument("--size", type=int, default=112)
    p.add_argument("--bbox-pad", type=float, default=0.0)
    p.add_argument("--nearest-bbox-tol", type=int, default=3)
    p.add_argument("--min-valid-ratio", type=float, default=0.75)
    p.add_argument("--min-box-side", type=int, default=8)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--continue-on-error", action="store_true", default=True)
    return p.parse_args()


def norm(s: str) -> str:
    s = str(s)
    if s.startswith("subject_"):
        s = s.split("subject_", 1)[1]
    return s.zfill(3)


def main():
    args = parse_args()
    script = Path(__file__).with_name("01_cache_one_subject_faces.py")
    if not script.exists():
        raise FileNotFoundError(f"Missing sibling script: {script}")

    if args.subjects:
        subjects = [norm(s) for s in args.subjects]
    else:
        subjects = sorted(
            p.name.split("subject_", 1)[1]
            for p in args.ada_root.glob("subject_*")
            if p.is_dir()
        )

    if not subjects:
        raise RuntimeError(f"No subject folders found under {args.ada_root}")

    print(f"Subjects found: {len(subjects)}")
    print(subjects)

    failed = []
    for i, sid in enumerate(subjects, 1):
        print(f"\n========== [{i}/{len(subjects)}] subject_{sid} ==========")

        cmd = [
            sys.executable, str(script),
            "--subject", sid,
            "--ada-root", str(args.ada_root),
            "--bbox-root", str(args.bbox_root),
            "--out-root", str(args.out_root),
            "--window-sec", str(args.window_sec),
            "--stride-sec", str(args.stride_sec),
            "--num-frames", str(args.num_frames),
            "--size", str(args.size),
            "--bbox-pad", str(args.bbox_pad),
            "--nearest-bbox-tol", str(args.nearest_bbox_tol),
            "--min-valid-ratio", str(args.min_valid_ratio),
            "--min-box-side", str(args.min_box_side),
        ]
        if args.overwrite:
            cmd.append("--overwrite")

        result = subprocess.run(cmd)
        if result.returncode != 0:
            failed.append(sid)
            print(f"[FAILED] subject_{sid}, returncode={result.returncode}")
            if not args.continue_on_error:
                raise SystemExit(result.returncode)

    print("\n================ ALL-SUBJECT CACHE SUMMARY ================")
    print(f"Attempted subjects: {len(subjects)}")
    print(f"Failed subjects   : {len(failed)}")
    if failed:
        print("Failed IDs        :", failed)
        raise SystemExit(2)
    print("All requested subjects completed successfully.")


if __name__ == "__main__":
    main()
