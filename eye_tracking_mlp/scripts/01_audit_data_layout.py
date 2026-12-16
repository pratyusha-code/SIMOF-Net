#!/usr/bin/env python3
from pathlib import Path
import re
from collections import Counter, defaultdict
import numpy as np

ROOT = Path("/path/to/work_dir/egoemotion_table8_9/raw_data/egoEMOTION")

MODS = [
    "pupils",
    "intensity",
    "fisherfaces",
    "gaze",
    "lbptop",
    "ecg",
    "eda",
    "rr",
    "blink",
    "imu_right",
    "ppg_ear",
    "ppg_nose",
    "et",
]

LABEL_NAMES = {
    "labels.npy",
    "label.npy",
    "emotion.npy",
    "emotions.npy",
    "y.npy",
    "target.npy",
    "targets.npy",
}

SPECIAL_FILES = {
    "task_times.npy",
}


def modality_of(p: Path):
    name = p.name.lower().strip()
    full = str(p).lower()

    # Order matters: ppg_ear before generic ppg, imu_right before imu, etc.
    if name.startswith("pupils"):
        return "pupils"
    if name.startswith("intensity"):
        return "intensity"
    if name.startswith("fisherfaces") or name.startswith("fisherface"):
        return "fisherfaces"
    if name.startswith("gaze"):
        return "gaze"
    if name.startswith("lbptop"):
        return "lbptop"
    if name.startswith("ecg"):
        return "ecg"
    if name.startswith("eda"):
        return "eda"
    if name.startswith("rr"):
        return "rr"
    if name.startswith("blink"):
        return "blink"
    if name.startswith("imu_right"):
        return "imu_right"
    if name.startswith("ppg_ear"):
        return "ppg_ear"
    if name.startswith("ppg_nose"):
        return "ppg_nose"
    if name == "et.npy" or name.startswith("et_"):
        return "et"

    # Fallback for nested layouts
    for m in MODS:
        if f"/{m}/" in full:
            return m

    return None


def subject_of(p: Path):
    """
    Supports both:
      subject_033/...
      participant_033/...
      sub_033/...
    and raw egoEMOTION layout:
      egoEMOTION/033/gaze.npy
    """
    s = str(p)

    m = re.search(
        r"(?:subject[_-]?|participant[_-]?|sub[_-]?)(\d{3}|\d+)",
        s,
        re.I,
    )
    if m:
        return m.group(1).zfill(3)

    # Raw egoEMOTION layout: one path component is exactly 3 digits.
    for part in p.parts:
        if re.fullmatch(r"\d{3}", part):
            return part

    return None


def is_90fps(p: Path):
    return "_90fps" in p.name.lower()


def safe_shape_dtype(p: Path):
    try:
        x = np.load(p, allow_pickle=True)
        return str(getattr(x, "shape", None)), str(getattr(x, "dtype", None))
    except Exception as e:
        return "LOAD_FAILED", repr(e)


def main():
    if not ROOT.exists():
        raise SystemExit(f"Missing data root: {ROOT}")

    npys = list(ROOT.rglob("*.npy"))

    print(f"ROOT: {ROOT}")
    print(f"Total .npy files: {len(npys)}")

    counts = Counter()
    counts_90fps = Counter()
    counts_non90 = Counter()

    subj = Counter()
    subj_by_mod = defaultdict(Counter)

    unresolved = []
    labels = []
    special = []
    examples = defaultdict(list)
    shape_examples = defaultdict(list)

    for p in npys:
        name = p.name.lower().strip()

        if name in SPECIAL_FILES:
            special.append(p)

        if name in LABEL_NAMES:
            labels.append(p)

        m = modality_of(p)

        if m:
            counts[m] += 1
            if is_90fps(p):
                counts_90fps[m] += 1
            else:
                counts_non90[m] += 1

            if len(examples[m]) < 6:
                examples[m].append(str(p))

            if len(shape_examples[m]) < 3:
                shp, dt = safe_shape_dtype(p)
                shape_examples[m].append((str(p), shp, dt))
        else:
            unresolved.append(p)

        s = subject_of(p)
        if s:
            subj[s] += 1
            if m:
                subj_by_mod[m][s] += 1

    print("\nRecognized modality file counts:")
    for k in sorted(counts):
        print(
            f"  {k:14s} total={counts[k]:4d} "
            f"non90={counts_non90[k]:4d} "
            f"90fps={counts_90fps[k]:4d}"
        )

    print(f"\nSubjects detected: {len(subj)}")
    print("  first:", sorted(subj)[:15])
    print("  last :", sorted(subj)[-15:])

    print("\nSubjects per modality:")
    for m in sorted(counts):
        ss = sorted(subj_by_mod[m])
        print(f"  {m:14s} subjects={len(ss):3d} first={ss[:8]}")

    print(f"\nSpecial files found: {len(special)}")
    for p in special:
        shp, dt = safe_shape_dtype(p)
        print(f"  {p}")
        print(f"    shape={shp}, dtype={dt}")

    print(f"\nCandidate label arrays: {len(labels)}")
    for p in labels[:20]:
        shp, dt = safe_shape_dtype(p)
        print(f"  {p}")
        print(f"    shape={shp}, dtype={dt}")

    print("\nExamples per modality:")
    for m in MODS:
        if examples[m]:
            print(f"\n[{m}]")
            for x in examples[m]:
                print(" ", x)

    print("\nShape/dtype examples per modality:")
    for m in MODS:
        if shape_examples[m]:
            print(f"\n[{m}]")
            for path, shp, dt in shape_examples[m]:
                print(f"  {path}")
                print(f"    shape={shp}, dtype={dt}")

    print(f"\nUnresolved .npy files: {len(unresolved)}")
    for p in unresolved[:80]:
        print(" ", p)

    print("\nRecommended next inspection:")
    print(
        "  python3 - <<'PY'\n"
        "import numpy as np\n"
        f"p='{ROOT}/task_times.npy'\n"
        "x=np.load(p, allow_pickle=True)\n"
        "print(type(x), getattr(x,'shape',None), getattr(x,'dtype',None))\n"
        "print(str(x)[:3000])\n"
        "try:\n"
        "    obj=x.item()\n"
        "    print('item type:', type(obj))\n"
        "    if isinstance(obj, dict):\n"
        "        print('keys:', list(obj.keys())[:20])\n"
        "        for k,v in list(obj.items())[:5]:\n"
        "            print('\\nKEY:', k)\n"
        "            print(type(v), str(v)[:1000])\n"
        "except Exception as e:\n"
        "    print('item failed:', e)\n"
        "PY"
    )


if __name__ == "__main__":
    main()