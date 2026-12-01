#!/bin/bash
# EgoHand results (one clip per cam, take_29..33) -> takes/take_XX/hand_EgoCam_X.npz on the exo timeline.
# env SELF_BOTTOM (default 30 in the script; run with 60; 0 = v1 partner rule)
# usage: to_takes.sh <C=v0,H=v0,L=v0,R=v0 (own-hand wrist-row gate per cam, upright view)> [out_subdir=takes]
# portable paths: see paths.env.example
: "${RLP_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)}"
[ -f "$RLP_ROOT/paths.env" ] && . "$RLP_ROOT/paths.env"
set -e
V0S=$1; TO=${2:-takes}
W=${RLP_ROOT}/processing_ws/processing_rl
D=$W/egohand/carry_table_4; S=$W/carry_table_4/work
for spec in C:20680: H:20598: L:20406: R:20547:rot180; do
  IFS=: read c A rot <<< "$spec"
  V0=$(tr , "\n" <<< "$V0S" | grep "^$c=" | cut -d= -f2)
  if [[ $rot == rot180 ]]; then R=$D/out/EgoCam_R_rot180_t29_33; K=$W/egohand/intrinsics_EgoCam_R_rot180_kb4.json; X=--rot180
  else R=$D/out/EgoCam_${c}_t29_33; K=$W/egohand/intrinsics_EgoCam_${c}_kb4.json; [[ $c == H ]] && K=$W/egohand/intrinsics_EgoCam_H_mono_kb4.json; X=; fi
  python3 $W/egohand/egohand_to_inspire.py --results $R --cam EgoCam_$c --timing $S/timing.json --takes $S/takes_sel.json \
    --out $D/$TO --kb4 $K --frame_offset $A --only_takes take_29 take_30 take_31 take_32 take_33 --save_kp --own_v0 $V0 --self_bottom ${SELF_BOTTOM:-30} $X \
    > $D/logs/to_takes_${c}_v0_${V0}.log 2>&1
  tail -5 $D/logs/to_takes_${c}_v0_${V0}.log
done
