#!/usr/bin/env python3
import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path("/path/to/work_dir/egoemotion_table8_9/raw_data/egoEMOTION")
EYE_FILES = ["et.npy", "gaze_90fps.npy", "pupils_90fps.npy", "intensity_90fps.npy", "lbptop.npy"]


def csv_info(path):
    with path.open(newline="", errors="replace") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    return {
        "columns": reader.fieldnames,
        "rows": len(rows),
        "first_rows": rows[:2],
    }


records = []
for subject in sorted(path for path in ROOT.iterdir() if path.is_dir() and path.name.isdigit()):
    item = {"subject": subject.name}
    for session in ["A", "B"]:
        path = subject / f"Session_{session}_{subject.name}.csv"
        item[f"session_{session}"] = csv_info(path) if path.exists() else None
    item["eye_arrays"] = {}
    for filename in EYE_FILES:
        path = subject / filename
        if path.exists():
            array = np.load(path, mmap_mode="r")
            item["eye_arrays"][filename] = {"shape": list(array.shape), "dtype": str(array.dtype)}
        else:
            item["eye_arrays"][filename] = None
    records.append(item)

summary = {
    "subjects": len(records),
    "session_A_csv": sum(record["session_A"] is not None for record in records),
    "session_B_csv": sum(record["session_B"] is not None for record in records),
    "complete_eye_arrays": sum(all(record["eye_arrays"].values()) for record in records),
    "records": records,
}
print(json.dumps(summary, indent=2))
