#!/usr/bin/env bash
# Final box pipeline for every take (after the MaMMA v1 batch): geometry-aware detection -> rest pose (upright or 6-DoF)
# -> SAM2 video masks -> multi-view tracker -> refinement -> render + contact eval. Summary to box_all_summary.txt.
#   bash run_box_all.sh [take numbers...]   (default 1..20)
# portable paths: see paths.env.example
: "${RLP_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
[ -f "$RLP_ROOT/paths.env" ] && . "$RLP_ROOT/paths.env"
set -uo pipefail
P=$(cd "$(dirname "$0")" && pwd); M=${RLP_ROOT}/mamma; DS=multiagent_26_7_8; TAG=${TAG:-v2}
C=$M/configs/examples/calib/${DS}_refined.yaml; BX=$P/object_mesh/box_26-7-8; TAKES=${@:-$(seq 1 20)}
source ~/miniconda3/etc/profile.d/conda.sh; conda activate mamma
for n in $TAKES; do
  T=$(printf take_%02d $n); O=$P/object_track/$T; A=$M/output/ma_masks/$TAG/$DS/$T; mkdir -p $O
  [ -f $A/DONE ] || { echo "$T SKIP (no MaMMA masks)"; continue; }
  rm -rf $P/object_mesh/masks_v2/$T
  (cd $M/segmentation && python $P/object_mesh/box_masks.py $M/data/$DS/$T/videos $P/object_mesh/masks_v2/$T 0,5,10,15 --calib $C) > $O/detect.log 2>&1
  python $P/object_mesh/finalize_box.py --calib $C --dims_from $BX/box_spec.json --take $T:$P/object_mesh/masks_v2/$T:$A:0,5,10,15 --out_dir $BX > $O/rest.log 2>&1 \
    || { echo "$T REST FAILED"; continue; }
  rm -rf $O/box_masks
  (cd $M/segmentation && python $P/object_track/box_video_masks.py --videos $M/data/$DS/$T/videos --calib $C --box_spec $BX/box_spec.json \
     --rest_pose $BX/rest_pose_$T.npz --out $O/box_masks) > $O/log.txt 2>&1 || { echo "$T MASKS FAILED"; continue; }
  python $P/object_track/track_box.py --videos $M/data/$DS/$T/videos --calib $C --box_spec $BX/box_spec.json --rest_pose $BX/rest_pose_$T.npz \
     --box_masks $O/box_masks --actor_masks $A --out $O >> $O/log.txt 2>&1 || { echo "$T TRACK FAILED"; continue; }
  python $P/object_track/refine_traj.py --traj $O/box_traj.npz --out $O/box_traj_refined.npz --check_views $M/data/$DS/$T/videos $C $O/box_masks $A >> $O/log.txt 2>&1 \
     || { echo "$T REFINE FAILED"; continue; }
  python $P/object_track/track_video.py $O/box_traj_refined.npz $M/data/$DS/$T/videos $C $P/renders/videos/${T}_box_track_refined.mp4 > /dev/null 2>&1
  python $P/object_track/eval_contact.py $O/box_traj_refined.npz $M/output/ma_3d/$TAG/$DS/$T > $O/contact.txt 2>&1
  echo "$T | rest: $(tail -1 $O/rest.log | sed 's/^take_[0-9]*: //') | IoU $(grep 'mean IoU' $O/log.txt | sed 's/.*-> refined //') | $(grep 'refined\]' $O/log.txt | grep -o 'accel[^,]*') | $(grep 'refined\]' $O/log.txt | grep -o 'z start.*')"
done
echo "=== box_all done"
