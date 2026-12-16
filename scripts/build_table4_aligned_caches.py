#!/usr/bin/env python3
"""Build separate, non-overwriting Session A/B caches for Table-4 configurations."""
import argparse
import importlib.util
from pathlib import Path


CONFIGS = {
    "wearable": ["ecg", "eda", "rr"],
    "egocentric": ["pupils", "intensity", "gaze", "lbptop", "ppg_nose", "imu_right"],
    "all": [
        "ecg", "eda", "rr", "pupils", "intensity", "gaze", "lbptop",
        "ppg_nose", "imu_right",
    ],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--builder", default="/tmp/build_aligned_cache.py")
    parser.add_argument("--config", choices=CONFIGS, required=True)
    parser.add_argument("--session", choices=["A", "B"], required=True)
    args = parser.parse_args()

    spec = importlib.util.spec_from_file_location("aligned_builder", args.builder)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.CACHE_ROOT = (
        Path("/path/to/work_dir/table4_aligned_cache") / args.config
    )
    module.build_cache(args.session, CONFIGS[args.config])


if __name__ == "__main__":
    main()
