#!/usr/bin/env bash
# x3 robot track for robot_carry_test: rest fit + SAM2 (GPU, serial) -> 6-DoF track (CPU, 4 parallel) -> refine + sheet
# portable paths: see paths.env.example
: "${RLP_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
[ -f "$RLP_ROOT/paths.env" ] && . "$RLP_ROOT/paths.env"
: "${RLP_MAMMA_PY:=python}"
set -uo pipefail
D=${RLP_ROOT}/processing_ws/processing_rl/object_track; PY=${RLP_MAMMA_PY}
L=$D/robot_carry_test/logs; mkdir -p $L; export CUDA_VISIBLE_DEVICES=0
cd ${RLP_ROOT}/mamma
for T in ${GPU_TAKES:-$@}; do
  echo "=== $T gpu $(date +%T)"
  $PY $D/rc_rest.py $T > $L/$T.rest.log 2>&1 && grep -E "start|end" $L/$T.rest.log | grep IoU
  $PY $D/rc_sam2.py $T 2>/dev/null > $L/$T.sam2.log && grep area $L/$T.sam2.log
done
cd $D
printf '%s\n' "$@" | xargs -P 6 -I{} sh -c "$PY rc_track.py {} > $L/{}.track.log 2>&1"
for T in "$@"; do tail -2 $L/$T.track.log; $PY rc_refine.py $T; $PY rc_sheet.py $T track.npz > /dev/null; done
echo "=== all done $(date +%T)"
