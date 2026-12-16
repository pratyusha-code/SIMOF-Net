#!/usr/bin/env python3
"""Inspect MATLAB 7.3/HDF5 objects and references without loading large arrays."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

if not hasattr(np, "typeDict"):
    np.typeDict = np.sctypeDict
import h5py


def attributes(node) -> dict[str, Any]:
    output = {}
    for key, value in node.attrs.items():
        if isinstance(value, bytes):
            output[key] = value.decode("utf-8", errors="replace")
        elif isinstance(value, np.ndarray):
            output[key] = str(value)
        else:
            output[key] = str(value)
    return output


def describe(node, file: h5py.File, depth: int, max_depth: int) -> dict[str, Any]:
    report: dict[str, Any] = {
        "name": node.name,
        "type": type(node).__name__,
        "attributes": attributes(node),
    }
    if isinstance(node, h5py.Dataset):
        report.update({"shape": list(node.shape), "dtype": str(node.dtype)})
        if node.dtype == h5py.ref_dtype and node.size and depth < max_depth:
            references = node[()].ravel(order="F")
            targets = []
            for reference in references[: min(3, len(references))]:
                if reference:
                    targets.append(describe(file[reference], file, depth + 1, max_depth))
            report["reference_examples"] = targets
    elif isinstance(node, h5py.Group) and depth < max_depth:
        report["children"] = {
            key: describe(node[key], file, depth + 1, max_depth)
            for key in list(node.keys())[:20]
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mat_file", type=Path)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with h5py.File(args.mat_file, "r") as handle:
        report = {
            "path": str(args.mat_file),
            "bytes": args.mat_file.stat().st_size,
            "root": {
                key: describe(handle[key], handle, 0, args.max_depth)
                for key in handle.keys()
                if key != "#refs#"
            },
            "reference_object_count": (
                len(handle["#refs#"]) if "#refs#" in handle else None
            ),
        }
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n")


if __name__ == "__main__":
    main()
