#!/usr/bin/env bash
# Ad-hoc: process every take of a session with the refined calibration.
#   bash run_session.sh <out_tag> [take numbers...]   (default: 1..20)
# Per take: MaMMA (cap, masks) -> 3D ID repair -> MaMMA (2d, 3d, vis) -> box masks -> box rest pose (fixed dims).
# portable paths: see paths.env.example
: "${RLP_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
[ -f "$RLP_ROOT/paths.env" ] && . "$RLP_ROOT/paths.env"
set -uo pipefail
TAG=$1; shift; TAKES=${@:-$(seq 1 20)}
P=$(cd "$(dirname "$0")" && pwd); M=${RLP_ROOT}/mamma; DS=multiagent_26_7_8
CALIB=$M/configs/examples/calib/${DS}_refined.yaml; LOG=$P/logs/$TAG; mkdir -p $LOG
source ~/miniconda3/etc/profile.d/conda.sh; conda activate mamma
for n in $TAKES; do
  T=$(printf take_%02d $n); echo "=== $T $(date +%T)"
  if ! bash $P/run_take.sh $T $CALIB $TAG > $LOG/$T.mamma.log 2>&1; then echo "$T MAMMA FAILED (see $LOG/$T.mamma.log)"; continue; fi
  grep -E "init frame|cam_.: frames|DAG completed" $LOG/$T.mamma.log
  BM=$P/object_mesh/masks_$TAG/$T
  (cd $M/segmentation && python $P/object_mesh/box_masks.py $M/data/$DS/$T/videos $BM 0,10,20,30) > $LOG/$T.box.log 2>&1
  python $P/object_mesh/finalize_box.py --calib $CALIB --dims_from $P/object_mesh/box_26-7-8/box_spec.json \
     --take $T:$BM:$M/output/ma_masks/$TAG/$DS/$T:0,10,20,30 --out_dir $P/object_mesh/box_26-7-8 >> $LOG/$T.box.log 2>&1 \
     && tail -1 $LOG/$T.box.log || echo "$T BOX FAILED (see $LOG/$T.box.log)"
done
echo "=== session done $(date +%T)"
