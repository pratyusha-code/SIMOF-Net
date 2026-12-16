#!/usr/bin/env bash
set -euo pipefail

cd /path/to/home/cvip_eye_tracking_mlp

bash scripts/00_make_scratch_dirs.sh

for SESSION in A B; do
  python3 scripts/02_build_aligned_cache.py --session "$SESSION"
done

for SESSION in A B; do
  bash scripts/10_run_phase1_individual_et.sh "$SESSION"
  bash scripts/20_run_phase2_grouped_et.sh "$SESSION"
  bash scripts/30_run_phase3_individual_physio.sh "$SESSION"
  bash scripts/40_run_phase4_grouped_physio.sh "$SESSION"
  bash scripts/50_run_phase5_et_plus_physio.sh "$SESSION"
done

python3 scripts/90_collect_results.py
