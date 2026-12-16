#!/usr/bin/env python3
"""Plot one cached face .npy file saved as (3,T,H,W)."""

import argparse
from pathlib import Path
import cv2
import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--npy", required=True, type=Path)
    p.add_argument("--out", default=None, type=Path)
    return p.parse_args()


def main():
    args = parse_args()
    x = np.load(args.npy)
    print("Path:", args.npy)
    print("Shape:", x.shape)
    print("Dtype:", x.dtype)
    print("Min:", x.min(), "Max:", x.max())

    if x.ndim != 4:
        raise ValueError("Expected 4D array")
    if x.shape[0] == 3:
        arr = x.transpose(1, 2, 3, 0)  # T,H,W,C
    elif x.shape[-1] == 3:
        arr = x
    else:
        raise ValueError(f"Cannot infer channel dimension from shape {x.shape}")

    arr = arr.astype(np.uint8)
    T, H, W, C = arr.shape
    cols = min(8, T)
    rows = int(np.ceil(T / cols))
    canvas = np.zeros((rows * H, cols * W, 3), dtype=np.uint8)
    for i in range(T):
        r, c = divmod(i, cols)
        canvas[r*H:(r+1)*H, c*W:(c+1)*W] = arr[i]

    out = args.out or args.npy.with_suffix(".preview.png")
    cv2.imwrite(str(out), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    print("Saved preview:", out)


if __name__ == "__main__":
    main()
