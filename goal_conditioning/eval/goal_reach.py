"""Where the bottle ends vs the goal (green tape) and vs the demo's set-down spot, per eval recording (final alive frame)."""
import sys, json, numpy as np
ref_dir, run_dir, it = sys.argv[1:4]
V = {v['name']: v for v in json.load(open(f'{ref_dir}/variants.json'))['variants']}
for t in sys.argv[4:]:
  r = np.load(f'{ref_dir}/a0/{t}.npz'); s = np.load(f'{run_dir}/eval_{int(it):06d}_{t}_a0.npz')
  al = s['alive'][:, 0].astype(bool); k = np.flatnonzero(al)[-1]; p = s['box_p'][k, 0]; goal = r['box_pos_w'][-1]
  dg = np.array(V[t]['goal'] + [0.0]); demo = goal - dg
  start_err = np.linalg.norm(s['box_p'][0, 0][:2] - r['box_pos_w'][0][:2])
  print(f'{t}: goal offset {np.linalg.norm(dg[:2])*100:4.1f} cm | final bottle to goal {np.linalg.norm(p[:2]-goal[:2])*100:4.1f} cm, to demo spot {np.linalg.norm(p[:2]-demo[:2])*100:4.1f} cm | upright {np.degrees(np.arccos(abs(1-2*(s["box_quat"][k,0,1]**2+s["box_quat"][k,0,2]**2)))):4.1f} deg')
