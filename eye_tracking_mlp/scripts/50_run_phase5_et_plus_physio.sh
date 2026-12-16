#!/usr/bin/env bash
set -euo pipefail
SESSION="${1:?Usage: $0 A|B}"
for EXP in \
  fusion_gazepupil_ecgeda \
  fusion_gazepupil_ecgrsp \
  fusion_gazepupil_edarsp \
  fusion_gazepupil_physall \
  fusion_etall_physall
do
  echo "===== SESSION ${SESSION} :: ${EXP} ====="
  python3 scripts/03_train_logo_mlp.py --session "$SESSION" --experiment "$EXP" \
    2>&1 | tee "/path/to/work_dir/cvip_eye_tracking_mlp_results/logs/${SESSION}_${EXP}.log"
done
