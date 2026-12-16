#!/usr/bin/env python3
from collections import Counter
from pathlib import Path

import numpy as np


RAW = Path("/path/to/work_dir/egoemotion_table8_9/raw_data/egoEMOTION")
CACHE = Path("/path/to/work_dir/et_image_cnn_cache/session_A")
MODALITIES = ["et.npy", "gaze_90fps.npy", "pupils_90fps.npy", "intensity_90fps.npy", "lbptop.npy"]


def main():
    cache_files = sorted(CACHE.glob("subject_*.npz"))
    label_counts, clip_shapes = Counter(), Counter()
    per_subject = []
    for path in cache_files:
        data = np.load(path, allow_pickle=True)
        labels, clips = data["labels"], data["clips"]
        label_counts.update(labels.tolist())
        clip_shapes[str(tuple(clips.shape[1:]))] += 1
        per_subject.append((path.stem.replace("subject_", ""), len(labels)))

    print("CACHE_SUBJECTS", len(cache_files))
    print("CACHE_CLIPS", sum(n for _, n in per_subject))
    print("CLIPS_PER_SUBJECT_MIN_MAX", min(n for _, n in per_subject), max(n for _, n in per_subject))
    print("CLASS_COUNTS", dict(sorted(label_counts.items())))
    print("CLIP_SHAPES", dict(clip_shapes))

    subjects = sorted(p for p in RAW.iterdir() if p.is_dir() and p.name.isdigit())
    print("RAW_SUBJECTS", len(subjects))
    for filename in MODALITIES:
        present, missing, bad, shapes, dtypes = [], [], [], Counter(), Counter()
        for subject in subjects:
            path = subject / filename
            if not path.exists():
                missing.append(subject.name)
                continue
            try:
                array = np.load(path, mmap_mode="r", allow_pickle=False)
                present.append(subject.name)
                shapes[str(tuple(array.shape))] += 1
                dtypes[str(array.dtype)] += 1
            except Exception as exc:
                bad.append((subject.name, str(exc)))
        print(
            "MODALITY",
            filename,
            "PRESENT",
            len(present),
            "MISSING",
            missing,
            "BAD",
            bad,
            "SHAPES",
            dict(shapes),
            "DTYPES",
            dict(dtypes),
        )


if __name__ == "__main__":
    main()
