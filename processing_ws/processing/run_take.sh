#!/usr/bin/env bash
# Ad-hoc: MaMMA on one take with automatic 3D ID repair.
#   bash run_take.sh <take_XX> <calib yaml> <out_tag>
# 1) ma_cap + ma_masks (tag <out_tag>_raw)  2) repair IDs -> tag <out_tag>  3) ma_2d/ma_3d/ma_vis on repaired masks
# portable paths: see paths.env.example
: "${RLP_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
[ -f "$RLP_ROOT/paths.env" ] && . "$RLP_ROOT/paths.env"
set -euo pipefail
TAKE=$1; CALIB=$(realpath $2); TAG=$3
P=$(cd "$(dirname "$0")" && pwd); M=${RLP_ROOT}/mamma; DS=multiagent_26_7_8
source ~/miniconda3/etc/profile.d/conda.sh; conda activate mamma; cd $M
python -m inference run --cfg $P/mamma_presets/masks_only.yaml --footage data/$DS --seq_name $TAKE --calib $CALIB --out-tag ${TAG}_raw
python $P/id_repair/repair_mask_ids.py --masks_in output/ma_masks/${TAG}_raw/$DS/$TAKE --masks_out output/ma_masks/$TAG/$DS/$TAKE --calib $CALIB
mkdir -p output/ma_cap/$TAG/$DS && rm -rf output/ma_cap/$TAG/$DS/$TAKE && cp -r output/ma_cap/${TAG}_raw/$DS/$TAKE output/ma_cap/$TAG/$DS/
python -m inference run --cfg $P/mamma_presets/${STAGE2_PRESET:-full}.yaml --footage data/$DS --seq_name $TAKE --calib $CALIB --out-tag $TAG
