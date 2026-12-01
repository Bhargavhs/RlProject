#!/usr/bin/env bash
# Run FoundationPose baseline jobs for one take inside the official docker image (patched nvdiffrast for sm_89 via PTX).
#   bash run_fp_docker.sh <take_XX>
# portable paths: see paths.env.example
: "${RLP_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
[ -f "$RLP_ROOT/paths.env" ] && . "$RLP_ROOT/paths.env"
: "${RLP_MULTIROBO_WS:=/home/justin/Documents/CISL-Projects/multirobo-workspace}"
T=$1
docker run --rm --gpus all --env NVIDIA_DISABLE_REQUIRE=1 --env TORCH_CUDA_ARCH_LIST="8.6+PTX" --ipc=host -v /home:/home \
  -v ${RLP_MULTIROBO_WS}/third_party/FoundationPose/../fp_patches/nvdiffrast_ops.py:/opt/conda/envs/my/lib/python3.8/site-packages/nvdiffrast/torch/ops.py:ro \
  -v ${RLP_MULTIROBO_WS}/third_party/FoundationPose/.torch_ext:/root/.cache/torch_extensions -w ${RLP_MULTIROBO_WS}/third_party/FoundationPose wenbowen123/foundationpose bash -c "
for cam in cam_1 cam_2 cam_3; do for mode in ${MODES:-da3 rgb}; do
  python ${RLP_ROOT}/processing_ws/processing/object_track/fp_bench/fp_run.py --videos ${RLP_ROOT}/mamma/data/multiagent_26_7_8/$T/videos --calib ${RLP_ROOT}/mamma/configs/examples/calib/multiagent_26_7_8_refined.yaml --box_spec ${RLP_ROOT}/processing_ws/processing/object_track/../object_mesh/box_26-7-8/box_spec.json \
    --box_masks ${RLP_ROOT}/processing_ws/processing/object_track/$T/box_masks --da3 ${RLP_ROOT}/processing_ws/processing/object_track/fp_bench/${T}_da3 --cam \$cam --mode \$mode --out ${RLP_ROOT}/processing_ws/processing/object_track/fp_bench/${T}_fp/fp_\${cam}_\${mode}.npz 2>&1 | grep -E 'ms/frame|Error|fatal' | head -3
done; done
chown -R 1012:1013 ${RLP_ROOT}/processing_ws/processing/object_track/fp_bench ${RLP_MULTIROBO_WS}/third_party/FoundationPose"
