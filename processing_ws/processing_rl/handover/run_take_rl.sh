#!/usr/bin/env bash
# MaMMA on one RL_Project take with 3D ID repair (same recipe as processing/run_take.sh, RL presets).
#   bash run_take_rl.sh <take_XX> [dataset=rl_hand_over_test] [tag=rl] [area_xy=2.5] [n_people=2]
# 1) ma_cap + ma_masks (tag <tag>_raw)  2) repair IDs (n_people actors) -> tag <tag>  3) ma_2d/ma_3d/ma_vis on repaired masks
# portable paths: see paths.env.example
: "${RLP_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
[ -f "$RLP_ROOT/paths.env" ] && . "$RLP_ROOT/paths.env"
set -euo pipefail
TAKE=$1; DS=${2:-rl_hand_over_test}; TAG=${3:-rl}; AREA=${4:-2.5}; NP=${5:-2}
H=$(cd "$(dirname "$0")" && pwd); PR=$H/../mamma_presets; ID=$H/../../processing/id_repair
M=${RLP_ROOT}/mamma; CALIB=$M/configs/examples/calib/$DS.yaml
source ~/miniconda3/etc/profile.d/conda.sh; conda activate mamma; cd $M
python -m inference run --cfg $PR/masks_only.yaml --footage data/$DS --seq_name $TAKE --calib $CALIB --out-tag ${TAG}_raw
test -f output/ma_masks/${TAG}_raw/$DS/$TAKE/DONE
python $ID/repair_mask_ids.py --masks_in output/ma_masks/${TAG}_raw/$DS/$TAKE --masks_out output/ma_masks/$TAG/$DS/$TAKE --calib $CALIB --area_xy $AREA --n_people $NP
mkdir -p output/ma_cap/$TAG/$DS && rm -rf output/ma_cap/$TAG/$DS/$TAKE && cp -r output/ma_cap/${TAG}_raw/$DS/$TAKE output/ma_cap/$TAG/$DS/
python -m inference run --cfg $PR/full.yaml --footage data/$DS --seq_name $TAKE --calib $CALIB --out-tag $TAG
test -f output/ma_3d/$TAG/$DS/$TAKE/DONE && echo "$TAKE OK"
