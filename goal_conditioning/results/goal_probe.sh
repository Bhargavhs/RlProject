# goal-swap probe: run <ckpt> on data/handover_sd_goalswap_s (goal +-8 cm in x / y, same start) and print where the bottle ended
# usage: bash results/goal_probe.sh <run_dir> <ckpt> <tag>
L=$1; CK=$2; TAG=$3; O=data/handover_sd_goalswap_s; mkdir -p logs/gc_swap
for n in 000 001 002 003; do env $(cat $L/env.txt) python supermimic/evaluate_multi.py --run_dir $L --ckpt $CK --ref_dir $O --takes take_06_g$n --record logs/gc_swap/${TAG}_take_06_g$n > /dev/null 2>&1; done
python - $O $TAG <<'PY'
import numpy as np, sys
O, TAG = sys.argv[1:3]
for n, lab in zip(('000','001','002','003'), ('+x','-x','+y','-y')):
  t = 'take_06_g' + n; s = np.load(f'logs/gc_swap/{TAG}_{t}_a0.npz'); r = np.load(f'{O}/a0/{t}.npz')
  k = np.flatnonzero(s['alive'][:, 0])[-1]; p = s['box_p'][k, 0]; demo = r['box_pos_demo'][-1]; goal = r['box_pos_w'][-1]
  print(f'goal {lab} 8 cm | bottle ended at {np.round((p-demo)[:2]*100,1)} cm from demo spot | to goal {np.linalg.norm((p-goal)[:2])*100:.1f} cm | alive {int(s["alive"][:,0].sum())}')
PY
