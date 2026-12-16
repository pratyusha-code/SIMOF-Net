#!/usr/bin/env python3
"""Audit exp1 metadata output size and NPZ shapes."""
import argparse
from pathlib import Path
import os
import numpy as np


def human(n):
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if n < 1024:
            return f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} PB"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    args = p.parse_args()
    root = Path(args.root)
    total = 0
    npy_count = 0
    for path in root.rglob("*"):
        if path.is_file():
            total += path.stat().st_size
            if path.suffix == ".npy":
                npy_count += 1
    print(f"Root       : {root}")
    print(f"Total size : {human(total)}")
    print(f".npy files : {npy_count}")
    if npy_count > 0:
        print("WARNING: This fixed pipeline should not create many .npy windows. Check old outputs mixed in this folder.")
    for npz in root.rglob("*.npz"):
        try:
            data = np.load(npz, allow_pickle=True)
            print(f"\nNPZ: {npz}")
            print(f"Size: {human(npz.stat().st_size)}")
            for k in data.files:
                arr = data[k]
                print(f"  {k}: shape={arr.shape}, dtype={arr.dtype}")
        except Exception as e:
            print(f"Could not read {npz}: {e}")

if __name__ == "__main__":
    main()
