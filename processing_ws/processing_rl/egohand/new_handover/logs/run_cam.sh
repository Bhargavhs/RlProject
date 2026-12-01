#!/bin/bash
# portable paths: see paths.env.example
: "${RLP_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)}"
[ -f "$RLP_ROOT/paths.env" ] && . "$RLP_ROOT/paths.env"
: "${RLP_MULTIROBO_WS:=/home/justin/Documents/CISL-Projects/multirobo-workspace}"
set -e
c=$1
cd ${RLP_MULTIROBO_WS}/third_party/IsaacCapture/src/python/isaaccapture_egopost
V=${RLP_ROOT}/processing_ws/processing_rl/egohand/new_handover/clips/EgoCam_${c}_take05.mp4
PYTHONPATH="$(pwd)" .venv/bin/python inference/hand_detector_2d/scripts/run_hand_detector.py --input $V --output_dir ${RLP_ROOT}/processing_ws/processing_rl/egohand/new_handover/bboxes --bbox_detector_config inference/hand_detector_2d/configs/rtdetr_sparse.yaml --intrinsics_json ${RLP_ROOT}/processing_ws/processing_rl/egohand/intrinsics_EgoCam_${c}_kb4.json --no-rectify_pixel_aspect_ratio > ${RLP_ROOT}/processing_ws/processing_rl/egohand/new_handover/logs/det_${c}.log 2>&1
export BBOX_DIR=${RLP_ROOT}/processing_ws/processing_rl/egohand/new_handover/bboxes
PYOPENGL_PLATFORM=egl PYTHONPATH="$(pwd)" .venv/bin/python inference/scripts/run_egohand_inference_pipeline.py --input $V --bbox_detector_config inference/hand_detector_2d/configs/saved_bboxes.yaml --intrinsics_json ${RLP_ROOT}/processing_ws/processing_rl/egohand/intrinsics_EgoCam_${c}_kb4.json --perspective_cropping --no_mesh --dtype bfloat16 --frame_batch_size 256 --no_save_videos --postprocessing_qc --output_dir ${RLP_ROOT}/processing_ws/processing_rl/egohand/new_handover/out > ${RLP_ROOT}/processing_ws/processing_rl/egohand/new_handover/logs/egohand_${c}.log 2>&1
echo DONE $c
