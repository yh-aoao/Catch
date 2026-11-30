#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
python scripts/evaluate_multitarget_catch.py \
  --models-file scripts/eval_bounce_tt_padel_reference_v1.json \
  --catalog ycb_objects/calibration_data/object_benchmark_bounce_tt_padel_reference_v1.json \
  --episodes 200 --instances 4 --jobs 2 --seed 51000 "$@"
