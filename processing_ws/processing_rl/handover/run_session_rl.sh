#!/usr/bin/env bash
# All takes of an RL_Project session: run_take_rl.sh + export_take_rl.py.  bash run_session_rl.sh take_02 take_03 ...
set -uo pipefail
H=$(cd "$(dirname "$0")" && pwd); source ~/miniconda3/etc/profile.d/conda.sh; conda activate mamma
for T in "$@"; do
  echo "=== $T $(date +%T)"
  if bash $H/run_take_rl.sh $T > $H/work/logs/rl_$T.log 2>&1; then
    grep -E "init frame|frames written" $H/work/logs/rl_$T.log
    python $H/export_take_rl.py $T 2>&1 | grep -E "body|cover|wrote|Error"
  else echo "$T FAILED (see work/logs/rl_$T.log)"; fi
done
echo "=== session done $(date +%T)"
