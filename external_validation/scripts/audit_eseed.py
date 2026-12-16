#!/usr/bin/env python3
"""Audit eSEE-d archives and MATLAB files without mutating the dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any


EXPECTED_ARCHIVES = {
    "eSEEd_v1.zip": ("1bbc5de8b8afd7eb741d2305a326e457", 3_078_361_367),
    "eSEEd_v2.zip": ("f666dcaafe8250b0cc4797430ef65ad0", 3_016_831_051),
}


def md5(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def summarize_mat_value(value: Any) -> dict[str, Any]:
    summary: dict[str, Any] = {"python_type": type(value).__name__}
    for attribute in ("shape", "dtype", "size"):
        if hasattr(value, attribute):
            summary[attribute] = str(getattr(value, attribute))
    return summary


def audit_mat(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        header = handle.read(128)
    report: dict[str, Any] = {
        "path": str(path),
        "bytes": path.stat().st_size,
        "header": header[:116].decode("latin-1", errors="replace").strip(),
    }
    if header.startswith(b"\x89HDF") or b"HDF5 schema" in header:
        import numpy as np

        # Compatibility for the cluster's h5py 2.10 + NumPy >= 1.24 stack.
        if not hasattr(np, "typeDict"):
            np.typeDict = np.sctypeDict
        import h5py

        with h5py.File(path, "r") as handle:
            report["format"] = "MATLAB v7.3/HDF5"
            report["root_keys"] = sorted(handle.keys())
            report["root_objects"] = {
                key: {
                    "type": type(handle[key]).__name__,
                    "shape": str(getattr(handle[key], "shape", "")),
                    "dtype": str(getattr(handle[key], "dtype", "")),
                }
                for key in handle.keys()
            }
    else:
        from scipy.io import whosmat

        report["format"] = "MATLAB level-5 or earlier"
        report["variables"] = [
            {"name": name, "shape": list(shape), "class": matlab_class}
            for name, shape, matlab_class in whosmat(path)
        ]
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("/path/to/work_dir/public_datasets/eSEE_d"),
    )
    parser.add_argument("--skip-hash", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    report: dict[str, Any] = {"root": str(args.root), "archives": {}, "mat_files": []}
    for filename, (expected_md5, expected_size) in EXPECTED_ARCHIVES.items():
        path = args.root / filename
        item: dict[str, Any] = {
            "exists": path.exists(),
            "expected_bytes": expected_size,
            "expected_md5": expected_md5,
        }
        if path.exists():
            item["bytes"] = path.stat().st_size
            item["size_valid"] = path.stat().st_size == expected_size
            if not args.skip_hash:
                item["md5"] = md5(path)
                item["md5_valid"] = item["md5"] == expected_md5
            try:
                with zipfile.ZipFile(path) as archive:
                    bad = archive.testzip()
                    item["zip_valid"] = bad is None
                    item["members"] = [
                        {
                            "name": entry.filename,
                            "compressed_bytes": entry.compress_size,
                            "bytes": entry.file_size,
                        }
                        for entry in archive.infolist()
                    ]
            except (OSError, zipfile.BadZipFile) as error:
                item["zip_valid"] = False
                item["zip_error"] = str(error)
        report["archives"][filename] = item

    for path in sorted(args.root.rglob("*.mat")):
        report["mat_files"].append(audit_mat(path))

    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n")


if __name__ == "__main__":
    main()
