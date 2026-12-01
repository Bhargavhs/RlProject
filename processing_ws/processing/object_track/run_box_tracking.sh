#!/usr/bin/env bash
# Box tracking for takes whose MaMMA v1 run + box rest pose exist: SAM2 video masks -> multi-view tracker -> refinement -> video.
#   bash run_box_tracking.sh <take numbers...>
# portable paths: see paths.env.example
: "${RLP_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
[ -f "$RLP_ROOT/paths.env" ] && . "$RLP_ROOT/paths.env"
set -uo pipefail
P=$(cd "$(dirname "$0")/.." && pwd); M=${RLP_ROOT}/mamma; DS=multiagent_26_7_8
C=$M/configs/examples/calib/${DS}_refined.yaml; BX=$P/object_mesh/box_26-7-8
source ~/miniconda3/etc/profile.d/conda.sh; conda activate mamma
for n in "$@"; do
  T=$(printf take_%02d $n); O=$P/object_track/$T; mkdir -p $O
  if [ ! -f $BX/rest_pose_$T.npz ] || [ ! -f $M/output/ma_masks/v1/$DS/$T/DONE ]; then echo "$T SKIP (missing rest pose or masks)"; continue; fi
  (cd $M/segmentation && python $P/object_track/box_video_masks.py --videos $M/data/$DS/$T/videos --calib $C --box_spec $BX/box_spec.json \
     --rest_pose $BX/rest_pose_$T.npz --out $O/box_masks) > $O/log.txt 2>&1 || { echo "$T MASKS FAILED"; continue; }
  python $P/object_track/track_box.py --videos $M/data/$DS/$T/videos --calib $C --box_spec $BX/box_spec.json --rest_pose $BX/rest_pose_$T.npz \
     --box_masks $O/box_masks --actor_masks $M/output/ma_masks/v1/$DS/$T --out $O >> $O/log.txt 2>&1 || { echo "$T TRACK FAILED"; continue; }
  python $P/object_track/refine_traj.py --traj $O/box_traj.npz --out $O/box_traj_refined.npz \
     --check_views $M/data/$DS/$T/videos $C $O/box_masks $M/output/ma_masks/v1/$DS/$T >> $O/log.txt 2>&1 || { echo "$T REFINE FAILED"; continue; }
  python $P/object_track/track_video.py $O/box_traj_refined.npz $M/data/$DS/$T/videos $C $P/renders/videos/${T}_box_track_refined.mp4 >> $O/log.txt 2>&1
  python $P/object_track/eval_contact.py $O/box_traj_refined.npz $M/output/ma_3d/v1/$DS/$T > $O/contact.txt 2>&1
  echo "$T $(grep 'mean IoU' $O/log.txt | tail -1) | $(grep refined $O/log.txt | grep accel | head -1 | cut -c1-90)"
done
