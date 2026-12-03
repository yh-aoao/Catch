#!/usr/bin/env bash
# Run from any directory; activate conda dcmm before invoking.
set -euo pipefail
if [[ $# -lt 1 ]]; then
  echo 'Usage: bash train_independent.sh {throw|roll|bounce|basket} [run.py options]' >&2
  exit 2
fi
student_task="$1"
shift
case "$student_task" in throw|roll|bounce|basket) ;; *) echo 'Unknown task' >&2; exit 2 ;; esac
bridge_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$bridge_dir/.."
python -m distillation_visual_bridge.run train \
  --config "$bridge_dir/configs/independent_focus.json" \
  --train-task "$student_task" \
  --output "$bridge_dir/runs/independent_${student_task}_focus_seed123" \
  --ablation full \
  --iterations 10000 --eval-start 5000 --eval-every 1000 --episodes 300 \
  --skip-teacher-baseline --allow-source-changes \
  "$@"
