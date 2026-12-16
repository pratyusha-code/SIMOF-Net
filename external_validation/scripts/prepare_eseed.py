#!/usr/bin/env python3
"""Convert eSEE-d MATLAB 7.3 recordings into compact temporal-token caches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

if not hasattr(np, "typeDict"):
    np.typeDict = np.sctypeDict
import h5py
from mat73_reader.reader import _load_mcos_refs


GAZE_FIELDS = (
    "confidence",
    "norm_pos_x",
    "norm_pos_y",
    "gaze_point_3d_x",
    "gaze_point_3d_y",
    "gaze_point_3d_z",
)
PUPIL_FIELDS = (
    "confidence",
    "norm_pos_x",
    "norm_pos_y",
    "diameter",
    "diameter_3d",
    "theta",
    "phi",
)
BLINK_FIELDS = ("event_count", "mean_duration", "mean_confidence")

VIDEO_METADATA = {
    1: ("american_history_x", "anger", 2, 0, 0),
    2: ("benny_and_joon", "tenderness", 0, 2, 2),
    3: ("blue_2", "neutral", 1, 1, 3),
    4: ("dreamlife_of_angels", "sadness", 0, 0, 1),
    5: ("ghost", "tenderness", 0, 2, 2),
    6: ("man_bites_dog_1", "disgust", 2, 0, 0),
    7: ("schindlers_list_1", "sadness", 0, 0, 1),
    8: ("schindlers_list_2", "anger", 2, 0, 0),
    9: ("the_lover", "neutral", 1, 1, 3),
    10: ("trainspotting_2", "disgust", 2, 0, 0),
}
# Tuple fields: recording, target emotion, arousal-3, valence-3, state-4.


def dereference(file: h5py.File, node):
    while isinstance(node, h5py.Dataset) and node.dtype == h5py.ref_dtype:
        references = [reference for reference in node[()].ravel(order="F") if reference]
        if len(references) != 1:
            return [file[reference] for reference in references]
        node = file[references[0]]
    return node


def field_node(file: h5py.File, structure, field: str):
    structure = dereference(file, structure)
    if isinstance(structure, list):
        if len(structure) != 1:
            raise ValueError(f"Ambiguous structure while reading {field}")
        structure = structure[0]
    if not isinstance(structure, h5py.Group) or field not in structure:
        available = list(structure.keys()) if isinstance(structure, h5py.Group) else []
        raise KeyError(f"Field {field!r} absent; available fields: {available}")
    return dereference(file, structure[field])


def numeric_vector(file: h5py.File, structure, field: str) -> np.ndarray:
    node = field_node(file, structure, field)
    if isinstance(node, list):
        arrays = [np.asarray(item[()]).reshape(-1, order="F") for item in node]
        value = np.concatenate(arrays) if arrays else np.empty(0)
    elif isinstance(node, h5py.Dataset):
        value = np.asarray(node[()]).reshape(-1, order="F")
    else:
        raise TypeError(f"{field} resolved to unsupported {type(node).__name__}")
    if value.dtype.kind not in "biufc":
        raise TypeError(f"{field} is non-numeric ({value.dtype})")
    return np.asarray(value, dtype=np.float64)


def resample(vector: np.ndarray, length: int) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64).reshape(-1)
    finite = np.isfinite(vector)
    if not finite.any():
        return np.full(length, np.nan, dtype=np.float32)
    positions = np.linspace(0.0, 1.0, len(vector))
    target = np.linspace(0.0, 1.0, length)
    if finite.sum() == 1:
        return np.full(length, vector[finite][0], dtype=np.float32)
    return np.interp(target, positions[finite], vector[finite]).astype(np.float32)


def temporal_matrix(
    file: h5py.File, structure, fields: tuple[str, ...], length: int
) -> np.ndarray:
    columns = [resample(numeric_vector(file, structure, field), length) for field in fields]
    return np.stack(columns, axis=-1)


def blink_matrix(file: h5py.File, structure, length: int) -> np.ndarray:
    try:
        timestamps = numeric_vector(file, structure, "start_timestamp")
        durations = numeric_vector(file, structure, "duration")
        confidence = numeric_vector(file, structure, "confidence")
    except (KeyError, TypeError, ValueError):
        return np.zeros((length, len(BLINK_FIELDS)), dtype=np.float32)
    count = min(len(timestamps), len(durations), len(confidence))
    if count == 0:
        return np.zeros((length, len(BLINK_FIELDS)), dtype=np.float32)
    timestamps, durations, confidence = (
        values[:count] for values in (timestamps, durations, confidence)
    )
    finite_time = np.isfinite(timestamps)
    if not finite_time.any():
        bins = np.linspace(0, count, length + 1, dtype=int)
        assignments = np.zeros(count, dtype=int)
        for index in range(length):
            assignments[bins[index] : bins[index + 1]] = index
    else:
        lower, upper = np.nanmin(timestamps), np.nanmax(timestamps)
        if upper <= lower:
            assignments = np.zeros(count, dtype=int)
        else:
            assignments = np.floor(
                (timestamps - lower) / (upper - lower) * length
            ).astype(int)
            assignments = np.clip(assignments, 0, length - 1)
    output = np.zeros((length, 3), dtype=np.float32)
    for index in range(length):
        selected = assignments == index
        output[index, 0] = int(selected.sum())
        if selected.any():
            output[index, 1] = np.nanmean(durations[selected])
            output[index, 2] = np.nanmean(confidence[selected])
    return output


def decode_characters(dataset: h5py.Dataset) -> str:
    return "".join(chr(int(value)) for value in dataset[()].reshape(-1))


def read_selected_table_columns(
    header: h5py.Dataset,
    file: h5py.File,
    mcos_references: np.ndarray,
    selected_fields: tuple[str, ...],
) -> dict[str, np.ndarray]:
    """Decode only requested MCOS table columns, avoiding large base_data cells."""
    header_values = header[()].reshape(-1)
    if len(header_values) != 6 or int(header_values[0]) != 0xDD000000:
        raise ValueError("Object is not a MATLAB MCOS table header")
    instance = int(header_values[4])
    block_start = 2 + (instance - 1) * 7
    flat_references = mcos_references.reshape(-1)
    data_references = file[flat_references[block_start]]
    name_references = file[flat_references[block_start + 5]]
    output = {}
    for column_index in range(data_references.shape[0]):
        name = decode_characters(file[name_references[column_index, 0]])
        if name not in selected_fields:
            continue
        values = file[data_references[column_index, 0]]
        if values.dtype.kind not in "biufc":
            raise TypeError(f"Selected column {name} is non-numeric ({values.dtype})")
        output[name] = np.asarray(values[()]).reshape(-1, order="F")
    return output


def selected_matrix(
    columns: dict[str, np.ndarray], fields: tuple[str, ...], length: int
) -> np.ndarray:
    missing = [field for field in fields if field not in columns]
    if missing:
        raise KeyError(f"Missing table columns: {missing}")
    return np.stack(
        [resample(columns[field], length) for field in fields],
        axis=-1,
    )


def blink_columns_matrix(columns: dict[str, np.ndarray], length: int) -> np.ndarray:
    required = ("start_timestamp", "duration", "confidence")
    if any(field not in columns for field in required):
        return np.zeros((length, len(BLINK_FIELDS)), dtype=np.float32)
    timestamps = np.asarray(columns["start_timestamp"], dtype=float)
    durations = np.asarray(columns["duration"], dtype=float)
    confidence = np.asarray(columns["confidence"], dtype=float)
    count = min(len(timestamps), len(durations), len(confidence))
    timestamps, durations, confidence = (
        values[:count] for values in (timestamps, durations, confidence)
    )
    finite = np.isfinite(timestamps)
    if not finite.any() or np.nanmax(timestamps) <= np.nanmin(timestamps):
        assignments = np.floor(np.arange(count) / max(count, 1) * length).astype(int)
    else:
        repaired_timestamps = timestamps.copy()
        repaired_timestamps[~finite] = np.interp(
            np.flatnonzero(~finite), np.flatnonzero(finite), timestamps[finite]
        )
        assignments = np.floor(
            (repaired_timestamps - np.nanmin(repaired_timestamps))
            / (np.nanmax(timestamps) - np.nanmin(timestamps))
            * length
        ).astype(int)
    assignments = np.clip(assignments, 0, length - 1)
    output = np.zeros((length, 3), dtype=np.float32)
    for index in range(length):
        selected = assignments == index
        output[index, 0] = int(selected.sum())
        if selected.any():
            output[index, 1] = np.nanmean(durations[selected])
            output[index, 2] = np.nanmean(confidence[selected])
    return output


def referenced_objects(file: h5py.File, node) -> list[Any]:
    node = dereference(file, node)
    if isinstance(node, list):
        return node
    if isinstance(node, h5py.Dataset) and node.dtype == h5py.ref_dtype:
        return [file[reference] for reference in node[()].ravel(order="F") if reference]
    return [node]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mat_file", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    samples: dict[str, list[Any]] = {
        "gaze": [],
        "pupil": [],
        "blink": [],
        "subjects": [],
        "recordings": [],
        "annotation": [],
        "arousal3": [],
        "valence3": [],
        "state4": [],
    }
    failures = []
    with h5py.File(args.mat_file, "r") as file:
        if "Data" not in file or "video" not in file["Data"]:
            raise KeyError(f"Root Data/video object absent; found {list(file.keys())}")
        mcos_references = _load_mcos_refs(file)
        if mcos_references is None:
            raise RuntimeError("MATLAB MCOS reference array is absent")
        subject_references = file["Data/video"][()].ravel(order="F")
        for subject_index, subject_reference in enumerate(subject_references, start=1):
            if not subject_reference:
                failures.append(
                    {"subject": subject_index, "video": None, "error": "empty subject reference"}
                )
                continue
            subject_videos = file[subject_reference]
            for video_index in range(1, 11):
                if video_index not in VIDEO_METADATA:
                    continue
                try:
                    position = video_index - 1
                    requested_columns = {
                        "gaze": GAZE_FIELDS,
                        "pupil": PUPIL_FIELDS,
                        "blinks": ("start_timestamp", "duration", "confidence"),
                        "annotation": ("Anger", "Tenderness", "Disgust", "Sadness"),
                    }
                    tables = {}
                    for table_name, selected_fields in requested_columns.items():
                        header_reference = subject_videos[table_name][position, 0]
                        header = file[header_reference]
                        tables[table_name] = read_selected_table_columns(
                            header, file, mcos_references, selected_fields
                        )
                    recording, _, arousal, valence, state = VIDEO_METADATA[video_index]
                    samples["gaze"].append(
                        selected_matrix(
                            tables["gaze"], GAZE_FIELDS, args.sequence_length
                        )
                    )
                    samples["pupil"].append(
                        selected_matrix(
                            tables["pupil"], PUPIL_FIELDS, args.sequence_length
                        )
                    )
                    samples["blink"].append(
                        blink_columns_matrix(tables["blinks"], args.sequence_length)
                    )
                    samples["subjects"].append(f"S{subject_index:02d}")
                    samples["recordings"].append(recording)
                    padded_annotation = np.full(4, np.nan, dtype=np.float32)
                    annotation_values = np.asarray(
                        [
                            tables["annotation"][field][0]
                            for field in requested_columns["annotation"]
                        ]
                    )
                    padded_annotation[: min(4, len(annotation_values))] = (
                        annotation_values[:4]
                    )
                    samples["annotation"].append(padded_annotation)
                    samples["arousal3"].append(arousal)
                    samples["valence3"].append(valence)
                    samples["state4"].append(state)
                except Exception as error:
                    failures.append(
                        {
                            "subject": subject_index,
                            "video": video_index,
                            "error": repr(error),
                        }
                    )
                    if args.strict:
                        raise

    if not samples["subjects"]:
        raise RuntimeError(
            "No samples decoded. Run inspect_mat73.py and review field layout. "
            f"First failures: {failures[:3]}"
        )
    metadata = {
        "dataset": "eSEE-d Version 2",
        "source": str(args.mat_file),
        "modalities": ["gaze", "pupil", "blink"],
        "modality_fields": {
            "gaze": list(GAZE_FIELDS),
            "pupil": list(PUPIL_FIELDS),
            "blink": list(BLINK_FIELDS),
        },
        "sequence_length": args.sequence_length,
        "sample_count": len(samples["subjects"]),
        "subject_count": len(set(samples["subjects"])),
        "label_definitions": {
            "arousal3": ["low", "medium", "high"],
            "valence3": ["negative", "medium", "positive"],
            "state4": ["high-arousal-negative-valence", "low-arousal-negative-valence", "low-arousal-positive-valence", "medium-arousal-medium-valence"],
        },
        "failures": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        metadata_json=json.dumps(metadata),
        modality_gaze=np.stack(samples["gaze"]),
        modality_pupil=np.stack(samples["pupil"]),
        modality_blink=np.stack(samples["blink"]),
        subjects=np.asarray(samples["subjects"]),
        recordings=np.asarray(samples["recordings"]),
        annotations=np.stack(samples["annotation"]),
        label_arousal3=np.asarray(samples["arousal3"], dtype=np.int64),
        label_valence3=np.asarray(samples["valence3"], dtype=np.int64),
        label_state4=np.asarray(samples["state4"], dtype=np.int64),
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
