"""Goal-sensitivity probe: copies of one task-goal pair whose set-down goal is moved to +-X / +-Y (cm) on the tabletop;
everything before the handover is identical. If the policy uses the goal input, the final bottle positions spread out.
  python results/goal_swap.py <ref_dir> <take> <out_dir> [--d 0.08]"""
import sys, os, json, shutil, numpy as np
ref, take, out = sys.argv[1:4]; dd = float(sys.argv[5]) if len(sys.argv) > 5 else 0.08
V = json.load(open(f'{ref}/variants.json')); ev = V['events']; h1, place = ev['handover'][1], ev['set_down']
t = np.arange(10_000, dtype=float)
def ss(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)
meta = []
for name, g in (('gx_p', (dd, 0)), ('gx_m', (-dd, 0)), ('gy_p', (0, dd)), ('gy_m', (0, -dd))):
  for k in (0, 1):
    d = dict(np.load(f'{ref}/a{k}/{take}.npz', allow_pickle=True)); T = len(d['box_pos_w'])
    demo = d['box_pos_demo']; cur = d['box_pos_w']
    r = ss((t[:T] - h1) / max(place - h1, 1))[:, None]
    newp = cur - (cur[-1] - demo[-1]) * r + np.array([g[0], g[1], 0.0]) * r  # replace the goal offset, keep the start part
    d['box_pos_w'] = newp.astype(cur.dtype); os.makedirs(f'{out}/a{k}', exist_ok=True); np.savez(f'{out}/a{k}/{take}_{name}.npz', **d)
  meta.append(dict(name=f'{take}_{name}', start=[0, 0], goal=[g[0], g[1]]))
s = next(v for v in V['variants'] if v['name'] == take)['start']
for m in meta: m['start'] = s
json.dump(dict(events=ev, variants=meta), open(f'{out}/variants.json', 'w'), indent=1); print('wrote', [m['name'] for m in meta])
