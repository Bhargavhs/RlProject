#!/bin/bash
# Render take 05 (and eval all takes) at every 1,000-iteration checkpoint of a residual run, as the checkpoints appear.
# usage: milestones.sh <run_name> <log>   e.g. milestones.sh handover_residual_dex3_v5 ~/rlproject_kjames/train_residual_dex3_v5.log
cd ~/rlproject_kjames/RlProject/supermimic; export HR_HAND=dex3 PYTHONPATH=..; U=~/rlproject_kjames/tools/bin/uv
T=logs/SuperMimic-GenCoord-G1/2026-12-08_22-16-02
until ls -d logs/handover_residual/*_$1 >/dev/null 2>&1; do sleep 30; done; R=$(ls -d logs/handover_residual/*_$1 | tail -1)
for it in 1000 2000 3000 4000 5000 5999; do
  until [ -f $R/model_$it.pt ] || grep -q Traceback $2; do sleep 60; done
  [ -f $R/model_$it.pt ] || exit 1; sleep 15
  [ -f $R/take_05_it$it.mp4 ] && continue
  timeout 1500 $U run python ../handover_rl/residual.py eval --tracker $T --policy $R/model_$it.pt --out $R/eval_it$it.json > $R/eval_it$it.txt 2>&1
  MUJOCO_GL=egl timeout 1200 $U run python ../handover_rl/residual.py render --tracker $T --takes take_05 --policy $R/model_$it.pt --out $R/take_05_it$it.mp4 > /dev/null 2>&1
  ~/rlproject_kjames/jobs/gifs.sh $R
done
