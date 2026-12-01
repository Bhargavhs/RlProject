#!/usr/bin/env bash
# v2 = v1 ID-repaired masks + bystander-piece cleaning + 3D-guided gap completion, then MaMMA 2d/3d/vis re-run.
#   bash run_v2.sh [take numbers...]   (default 1..20)
# portable paths: see paths.env.example
: "${RLP_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
[ -f "$RLP_ROOT/paths.env" ] && . "$RLP_ROOT/paths.env"
set -uo pipefail
P=$(cd "$(dirname "$0")" && pwd); M=${RLP_ROOT}/mamma; DS=multiagent_26_7_8
C=$M/configs/examples/calib/${DS}_refined.yaml; TAKES=${@:-$(seq 1 20)}; LOG=$P/logs/v2; mkdir -p $LOG
source ~/miniconda3/etc/profile.d/conda.sh; conda activate mamma
for n in $TAKES; do
  T=$(printf take_%02d $n); echo "=== $T $(date +%T)"
  mkdir -p $M/output/ma_masks/v2/$DS $M/output/ma_cap/v2/$DS
  rm -rf $M/output/ma_masks/v2/$DS/$T $M/output/ma_cap/v2/$DS/$T $M/output/ma_2d/v2/$DS/$T $M/output/ma_3d/v2/$DS/$T $M/output/ma_vis/v2/$DS/$T
  cp -r $M/output/ma_masks/v1/$DS/$T $M/output/ma_masks/v2/$DS/ && cp -r $M/output/ma_cap/v1/$DS/$T $M/output/ma_cap/v2/$DS/
  (cd $M/segmentation && python $P/id_repair/complete_masks.py --take_dir $M/output/ma_masks/v2/$DS/$T --videos $M/data/$DS/$T/videos --calib $C) > $LOG/$T.complete.log 2>&1 \
    || { echo "$T COMPLETE FAILED"; continue; }
  grep -E "^cam_|cleaned" $LOG/$T.complete.log
  (cd $M && python -m inference run --cfg $P/mamma_presets/full.yaml --footage data/$DS --seq_name $T --calib $C --out-tag v2) > $LOG/$T.mamma.log 2>&1
  grep -q "DAG completed with failures" $LOG/$T.mamma.log && echo "$T MAMMA FAILED" || echo "$T ok"
done
echo "=== v2 done $(date +%T)"
