#!/usr/bin/env bash
# robot_carry_test: MaMMA (run_take_rl.sh) -> export -> floor shift, per take. bash run_all.sh take_01 take_02 ...
# portable paths: see paths.env.example
: "${RLP_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
[ -f "$RLP_ROOT/paths.env" ] && . "$RLP_ROOT/paths.env"
: "${RLP_MAMMA_PY:=python}"
set -uo pipefail
H=${RLP_ROOT}/processing_ws/processing_rl/handover; W=${RLP_ROOT}/processing_ws/processing_rl/robot_carry/work
PY=${RLP_MAMMA_PY}; export CUDA_VISIBLE_DEVICES=0
for T in "$@"; do
  echo "=== $T $(date +%T)"
  if bash $H/run_take_rl.sh $T rl_robot_carry_test rl 2.5 2 > $W/logs/rl_$T.log 2>&1 && test -f ${RLP_ROOT}/mamma/output/ma_vis/rl/rl_robot_carry_test/$T/DONE; then
    grep -E "frames written" $W/logs/rl_$T.log | sort -u
    $PY $H/export_take_rl.py $T --ds rl_robot_carry_test --tag rl --out_dir $H/../export/robot_carry_test --takes_json $W/takes.json 2>&1 | grep -E "^body|cover|wrote|Error"
    $PY $W/shift_floor.py $H/../export/robot_carry_test/$T.npz
  else echo "$T FAILED (see logs/rl_$T.log)"; grep -E "ERROR" $W/logs/rl_$T.log | tail -3; fi
done
echo "=== all done $(date +%T)"
