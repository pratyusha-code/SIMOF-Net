#!/usr/bin/env python3
from pathlib import Path
import json, csv

ROOT = Path("/path/to/work_dir/cvip_eye_tracking_mlp_results")
rows = []
for p in ROOT.glob("session_*/*/seed_*/summary.json"):
    d = json.loads(p.read_text())
    rows.append(d)
rows.sort(key=lambda x:(x["session"], x["experiment"], x["seed"]))

out = ROOT/"ALL_MLP_LOGO_RESULTS.csv"
if not rows:
    raise SystemExit("No summary.json files found.")
keys = sorted({k for r in rows for k in r})
with out.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader(); w.writerows(rows)
print(f"Saved {out}")
