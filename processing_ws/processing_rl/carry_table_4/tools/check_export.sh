#!/usr/bin/env bash
# id_check + generalized export (4 neutral bodies, matched to take_29) for one take. bash check_export.sh take_XX [tag=rl]
set -euo pipefail
TAKE=$1; TAG=${2:-rl}; T=$(cd "$(dirname "$0")" && pwd); C=$T/..
source ~/miniconda3/etc/profile.d/conda.sh; conda activate mamma
python $T/id_check.py $TAKE --tag $TAG --out $C/work/idcheck/${TAKE}_$TAG --sheet 6 --width 480 2>&1 | grep -v Warn | cut -c1-900
cd $C/../handover
python export_take_rl.py $TAKE --ds rl_carry_table_4_agent_test --tag $TAG --out_dir ../export/carry_table_4_agent_test \
  --takes_json ../carry_table_4/work/takes_sel.json --n_people 4 --ref_take take_29 2>&1 | grep -v Warn
