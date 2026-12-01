#!/usr/bin/env bash
# carry_table_4_agent_test variant of handover/run_take_rl.sh (2026-11-28): MaMMA's own ma_masks mis-tracks 4 people
# (duplicate / collapsed / missing IDs), so masks come from per-frame YOLO12x+SAM2 (det_masks.py, tag <tag>_det),
# then the 3D ID repair (N people, floor-point init, appearance 2nd pass) -> tag <tag>, then ma_2d/ma_3d/ma_vis.
#   [REPAIR_EXTRA='--app_ok 0.35 --app_margin 0.1'] bash run_take_det.sh <take_XX> [dataset=rl_carry_table_4_agent_test] [tag=rl] [area_xy=2.5] [n_people=4]
# portable paths: see paths.env.example
: "${RLP_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
[ -f "$RLP_ROOT/paths.env" ] && . "$RLP_ROOT/paths.env"
set -euo pipefail
TAKE=$1; DS=${2:-rl_carry_table_4_agent_test}; TAG=${3:-rl}; AREA=${4:-2.5}; NP=${5:-4}; EXTRA=${REPAIR_EXTRA:-}
T=$(cd "$(dirname "$0")" && pwd); PR=$T/../../mamma_presets; ID=$T/../../../processing/id_repair
M=${RLP_ROOT}/mamma; CALIB=$M/configs/examples/calib/$DS.yaml
source ~/miniconda3/etc/profile.d/conda.sh; conda activate mamma; cd $M
test -f output/ma_masks/${TAG}_raw/$DS/$TAKE/DONE || python -m inference run --cfg $PR/masks_only.yaml --footage data/$DS --seq_name $TAKE --calib $CALIB --out-tag ${TAG}_raw
test -f output/ma_masks/${TAG}_det/$DS/$TAKE/DONE || python $T/det_masks.py --videos data/$DS/$TAKE/videos --out output/ma_masks/${TAG}_det/$DS/$TAKE --like output/ma_masks/${TAG}_raw/$DS/$TAKE
python $ID/repair_mask_ids.py --masks_in output/ma_masks/${TAG}_det/$DS/$TAKE --masks_out output/ma_masks/$TAG/$DS/$TAKE --calib $CALIB --area_xy $AREA --n_people $NP --videos data/$DS/$TAKE/videos --w_app 1.0 $EXTRA
rm -rf output/ma_2d/$TAG/$DS/$TAKE output/ma_3d/$TAG/$DS/$TAKE output/ma_vis/$TAG/$DS/$TAKE   # stale stages of a previous run
mkdir -p output/ma_cap/$TAG/$DS && rm -rf output/ma_cap/$TAG/$DS/$TAKE && cp -r output/ma_cap/${TAG}_raw/$DS/$TAKE output/ma_cap/$TAG/$DS/
python -m inference run --cfg $PR/full.yaml --footage data/$DS --seq_name $TAKE --calib $CALIB --out-tag $TAG
test -f output/ma_3d/$TAG/$DS/$TAKE/DONE && echo "$TAKE OK"
