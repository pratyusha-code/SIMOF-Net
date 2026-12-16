#!/usr/bin/env python3
"""
Cache webcam face-crop windows for ALL subjects.
This wraps the same robust logic as the one-subject script.

Run this only after you inspect one subject and confirm the cached .npy/.png look correct.
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from tqdm import tqdm


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ada_root", required=True, type=Path)
    p.add_argument("--bbox_root", required=True, type=Path)
    p.add_argument("--out_root", required=True, type=Path)
    p.add_argument("--script1_path", default=None, type=Path,
                   help="Path to 01_cache_face_windows_one_subject.py. Default: same folder.")
    p.add_argument("--subjects", nargs="*", default=None,
                   help="Optional list like 005 006 007. If omitted, all subject_* folders in ada_root are used.")
    p.add_argument("--stream", default="webcam.mp4")
    p.add_argument("--bbox_file", default="webcam_face_bboxes.json")
    p.add_argument("--clip_len", default=16, type=int)
    p.add_argument("--frame_size", default=112, type=int)
    p.add_argument("--window_sec", default=4.0, type=float)
    p.add_argument("--stride_sec", default=2.0, type=float)
    p.add_argument("--pad", default=0.35, type=float)
    p.add_argument("--min_bbox_frac", default=0.50, type=float)
    p.add_argument("--max_windows_per_emotion", default=-1, type=int)
    p.add_argument("--save_preview", action="store_true")
    p.add_argument("--preview_per_emotion", default=1, type=int)
    p.add_argument("--skip_existing", action="store_true")
    return p.parse_args()


def norm_subject(s: str) -> str:
    return s if s.startswith("subject_") else f"subject_{s.zfill(3)}"


def discover_subjects(ada_root: Path):
    return sorted([p.name for p in ada_root.iterdir() if p.is_dir() and p.name.startswith("subject_")])


def load_script1(script_path: Path):
    spec = importlib.util.spec_from_file_location("cache_one", script_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cache_one"] = mod
    spec.loader.exec_module(mod)
    return mod


class Obj:
    pass


def main():
    args = parse_args()
    script1 = args.script1_path or (Path(__file__).parent / "01_cache_face_windows_one_subject.py")
    mod = load_script1(script1)

    subjects = [norm_subject(s) for s in args.subjects] if args.subjects else discover_subjects(args.ada_root)
    args.out_root.mkdir(parents=True, exist_ok=True)

    global_summary = []
    failed = []

    for subject in tqdm(subjects, desc="All subjects"):
        subj_out = args.out_root / subject
        if args.skip_existing and (subj_out / "cache_summary.json").exists():
            print(f"[SKIP existing] {subject}")
            continue

        one = Obj()
        for k, v in vars(args).items():
            setattr(one, k, v)
        one.subject = subject

        try:
            mod.process_subject(one)
            summary_path = subj_out / "cache_summary.json"
            if summary_path.exists():
                data = json.loads(summary_path.read_text())
                total = sum(x.get("saved_windows", 0) for x in data)
                global_summary.append({"subject": subject, "saved_windows": total, "status": "ok"})
        except Exception as e:
            print(f"[FAILED] {subject}: {e}")
            failed.append({"subject": subject, "error": repr(e)})
            global_summary.append({"subject": subject, "saved_windows": 0, "status": "failed", "error": repr(e)})

    with open(args.out_root / "all_subjects_cache_summary.json", "w") as f:
        json.dump(global_summary, f, indent=2)
    with open(args.out_root / "failed_subjects.json", "w") as f:
        json.dump(failed, f, indent=2)

    print("\n========== ALL SUBJECT CACHE DONE ==========")
    print(f"Subjects attempted: {len(subjects)}")
    print(f"Failed: {len(failed)}")
    print(f"Summary: {args.out_root / 'all_subjects_cache_summary.json'}")


if __name__ == "__main__":
    main()
