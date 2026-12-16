#!/usr/bin/env python3
"""Create leakage-auditable CEAP-360VR windows for matched DL experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load(path: Path):
    return json.loads(path.read_text())


def videos(path: Path, top: str, video_key: str):
    item = load(path)[top][0]
    return item["ParticipantID"], {v["VideoID"]: v for v in item[video_key]}


def interpolate(records, fields, grid):
    if not records:
        return np.full((len(grid), len(fields)), np.nan, np.float32)
    time = np.asarray([x["TimeStamp"] for x in records], float)
    order = np.argsort(time)
    time = time[order]
    result = []
    for field in fields:
        values = np.asarray([x.get(field, np.nan) for x in records], float)[order]
        valid = np.isfinite(time) & np.isfinite(values)
        if valid.sum() < 2:
            result.append(np.full(len(grid), np.nan))
        else:
            result.append(np.interp(grid, time[valid], values[valid],
                                    left=np.nan, right=np.nan))
    return np.stack(result, axis=-1).astype(np.float32)


def combine(video, specifications, grid):
    pieces = [interpolate(video[key], fields, grid) for key, fields in specifications]
    return np.concatenate(pieces, axis=-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/ceap.json"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    root = Path(cfg["data_root"])
    output = args.output or Path(cfg["cache_root"]) / "ceap_sequences.npz"
    length, width = cfg["sequence_length"], cfg["window_seconds"]
    rows = {name: [] for name in ("physiology", "ocular", "head")}
    labels = {name: [] for name in ("arousal2", "valence2", "quadrant4")}
    subjects, recordings, windows = [], [], []
    failures = []
    annotation_dir = root / "3_AnnotationData/Transformed"
    for annotation_path in sorted(annotation_dir.glob("P*_Annotation_TransData.json")):
        participant = annotation_path.name.split("_")[0]
        try:
            subject, annotation = videos(annotation_path, "ContinuousAnnotation_TransData",
                                         "Video_Annotation_TransData")
            _, behavior = videos(root / f"4_BehaviorData/Transformed/{participant}_Behavior_TransData.json",
                                 "Behavior_TransData", "Video_Behavior_TransData")
            _, physio = videos(root / f"5_PhysioData/Transformed/{participant}_Physio_TransData.json",
                               "Physio_TransData", "Video_Physio_TransData")
            for video_id in sorted(set(annotation) & set(behavior) & set(physio)):
                ann = annotation[video_id]["TimeStamp_Valence_Arousal"]
                maximum = min(60.0, max(x["TimeStamp"] for x in ann))
                for start in np.arange(0.0, maximum - width + 1e-6, width):
                    stop = start + width
                    grid = np.linspace(start, stop, length, endpoint=False)
                    selected = [x for x in ann if start <= x["TimeStamp"] < stop]
                    if len(selected) < 2:
                        continue
                    valence = float(np.mean([x["Valence"] for x in selected]))
                    arousal = float(np.mean([x["Arousal"] for x in selected]))
                    rows["physiology"].append(combine(physio[video_id], [
                        ("EDA_TransData", ("EDA",)), ("BVP_TransData", ("BVP",)),
                        ("HR_TransData", ("HR",)), ("IBI_TransData", ("IBI",)),
                        ("SKT_TransData", ("SKT",)),
                    ], grid))
                    rows["ocular"].append(combine(behavior[video_id], [
                        ("EM", ("Pitch", "Yaw")), ("LEM", ("Pitch", "Yaw")),
                        ("REM", ("Pitch", "Yaw")), ("LPD", ("PD",)), ("RPD", ("PD",)),
                    ], grid))
                    rows["head"].append(combine(behavior[video_id], [
                        ("HM", ("Pitch", "Yaw")),
                    ], grid))
                    a, v = int(arousal >= 5.0), int(valence >= 5.0)
                    labels["arousal2"].append(a)
                    labels["valence2"].append(v)
                    labels["quadrant4"].append(a * 2 + v)
                    subjects.append(subject)
                    recordings.append(video_id)
                    windows.append(start)
        except Exception as error:
            failures.append({"subject": participant, "error": repr(error)})
    arrays = {f"modality_{k}": np.stack(v) for k, v in rows.items()}
    arrays.update({f"label_{k}": np.asarray(v, np.int64) for k, v in labels.items()})
    metadata = {
        "dataset": cfg["dataset"], "modalities": list(rows), "sequence_length": length,
        "window_seconds": width, "num_samples": len(subjects),
        "num_subjects": len(set(subjects)), "failures": failures,
        "label_threshold": 5.0,
        "protocol_note": "non-overlapping windows; normalization is fitted per outer training fold",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays, subjects=np.asarray(subjects),
                        recordings=np.asarray(recordings), window_start=np.asarray(windows),
                        metadata_json=np.asarray(json.dumps(metadata)))
    print(json.dumps(metadata, indent=2))
    for name, values in arrays.items():
        if name.startswith("modality_"):
            print(name, values.shape, "finite", np.isfinite(values).mean())
    for name, values in labels.items():
        print(name, dict(zip(*np.unique(values, return_counts=True))))


if __name__ == "__main__":
    main()
