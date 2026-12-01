#!/usr/bin/env bash
# Bottle tracking for RL_Project hand_over_test takes: colour detect -> colour fit -> SAM2 masks -> SAM2 fit -> refine -> render.
#   bash run_bottle.sh take_03 take_01 ...
# portable paths: see paths.env.example
: "${RLP_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
[ -f "$RLP_ROOT/paths.env" ] && . "$RLP_ROOT/paths.env"
set -uo pipefail
H=$(cd "$(dirname "$0")" && pwd); M=${RLP_ROOT}/mamma
source ~/miniconda3/etc/profile.d/conda.sh; conda activate mamma
for T in "$@"; do
  mkdir -p $H/$T; L=$H/$T/log.txt; : > $L
  ( cd $H && python detect_bottle.py $T && python track_bottle.py $T --masks colour ) >> $L 2>&1 || { echo "$T STAGE0/1 FAILED"; continue; }
  ( cd $M/segmentation && PYTHONPATH=$H python $H/bottle_sam2.py $T ) 2>&1 | grep -v -E 'frame loading|propagate in video|Warning' >> $L || { echo "$T SAM2 FAILED"; continue; }
  ( cd $H && python track_bottle.py $T --masks sam2 && python refine_bottle.py $T && python render_bottle.py $T ) >> $L 2>&1 || { echo "$T FIT FAILED"; continue; }
  echo "$T done: $(grep 'mean IoU per cam' $L | tail -1 | cut -c1-60) | $(grep 'accel p95' $L | tail -1)"
done
