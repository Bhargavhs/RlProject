#!/bin/bash
# usage: run_cam.sh <C|H|L|R> [det|ego|pose|all]   (each heavy step under the shared flock; one at a time)
# portable paths: see paths.env.example
: "${RLP_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)}"
[ -f "$RLP_ROOT/paths.env" ] && . "$RLP_ROOT/paths.env"
: "${RLP_MULTIROBO_WS:=/home/justin/Documents/CISL-Projects/multirobo-workspace}"
set -e
c=$1; step=${2:-all}
LOCK=/home/justin/.claude/jobs/ed703a5e/tmp/heavy.lock
W=${RLP_ROOT}/processing_ws/processing_rl/egohand
D=$W/carry_table_4
V=$D/clips/EgoCam_${c}_t29_33.mp4
K=${KB4:-$W/intrinsics_EgoCam_${c}_kb4.json}
BB=${BBOX_DIR:-$D/bboxes}
OUT=${OUT_DIR:-$D/out}
cd ${RLP_MULTIROBO_WS}/third_party/IsaacCapture/src/python/isaaccapture_egopost
if [[ $step == det || $step == all ]]; then
  free -g | head -2
  flock $LOCK env PYTHONPATH="$(pwd)" .venv/bin/python inference/hand_detector_2d/scripts/run_hand_detector.py --input $V --output_dir $D/bboxes --bbox_detector_config inference/hand_detector_2d/configs/rtdetr_sparse.yaml --intrinsics_json $K --no-rectify_pixel_aspect_ratio > $D/logs/det_${c}.log 2>&1
fi
if [[ $step == ego || $step == all ]]; then
  free -g | head -2
  flock $LOCK env BBOX_DIR=$BB PYOPENGL_PLATFORM=egl PYTHONPATH="$(pwd)" .venv/bin/python inference/scripts/run_egohand_inference_pipeline.py --input $V --bbox_detector_config inference/hand_detector_2d/configs/saved_bboxes.yaml --intrinsics_json $K --perspective_cropping --no_mesh --dtype bfloat16 --frame_batch_size 256 --no_save_videos --postprocessing_qc --output_dir $OUT > $D/logs/egohand_${c}${TAG}.log 2>&1
fi
if [[ $step == pose || $step == all ]]; then
  free -g | head -2
  source ~/miniconda3/etc/profile.d/conda.sh && conda activate mamma
  cd $W
  flock $LOCK python person_pose.py --video $V --results $OUT/EgoCam_${c}_t29_33 --out $OUT/EgoCam_${c}_t29_33/persons.npz --sequential > $D/logs/pose_${c}${TAG}.log 2>&1
fi
echo DONE $c $step
