#!/usr/bin/env bash
set -euo pipefail
SESSION="${1:?Usage: $0 A|B}"
for EXP in et_pupils et_intensity et_fisherfaces et_gaze et_microexp; do
  echo "===== SESSION ${SESSION} :: ${EXP} ====="
  python3 scripts/03_train_logo_mlp.py --session "$SESSION" --experiment "$EXP" \
    2>&1 | tee "/path/to/work_dir/cvip_eye_tracking_mlp_results/logs/${SESSION}_${EXP}.log"
done
