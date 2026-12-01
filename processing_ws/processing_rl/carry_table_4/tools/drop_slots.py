"""Make isolated wrong 2D slot-frames invisible (2026-11-28). id_check.py flags slot/frames whose ma_2d landmarks are
closer to another fitted body than to their own (swap) or far from their own (> --drop_px): typically a single frame
where the 3D mask repair attached a neighbour's mask to a hidden person. Persistent swaps should go through
handover/repair_2d_ids.py instead; this only zeroes visibilities (all other arrays untouched) and prepares the out tag
(ma_cap copy, ma_masks symlink) so `inference run --cfg full.yaml --out-tag <out_tag>` re-runs only ma_3d / ma_vis.
  python drop_slots.py take_29 --err work/idcheck/take_29_rl_err.npz [--tag rl] [--out_tag rl_fix] [--margin 15] [--drop_px 60]
"""
import os as _rlp_os  # portable paths: see paths.env.example
_RLP_ROOT = _rlp_os.environ.get('RLP_ROOT') or _rlp_os.path.normpath(_rlp_os.path.join(_rlp_os.path.dirname(_rlp_os.path.abspath(__file__)), '../../../..'))
import argparse, json, os, shutil
import numpy as np
M = f'{_RLP_ROOT}/mamma'
ap = argparse.ArgumentParser(); ap.add_argument('take'); ap.add_argument('--err', required=True)
ap.add_argument('--ds', default='rl_carry_table_4_agent_test'); ap.add_argument('--tag', default='rl'); ap.add_argument('--out_tag', default='rl_fix')
ap.add_argument('--margin', type=float, default=15.0); ap.add_argument('--drop_px', type=float, default=60.0)
a = ap.parse_args()
E = np.load(a.err); src = f'{M}/output/ma_2d/{a.tag}/{a.ds}/{a.take}'; dst = f'{M}/output/ma_2d/{a.out_tag}/{a.ds}/{a.take}'
if os.path.exists(dst): shutil.rmtree(dst)
shutil.copytree(src, dst); rep = {}
for c in E.files:
    err = E[c]; T, B, _ = err.shape; D = dict(np.load(f'{src}/{c}.npz', allow_pickle=True)); drop = []
    for s in range(B):
        d = err[:, s, s]; o = np.nanmin(np.where(np.eye(B, dtype=bool)[s], np.inf, err[:, s]), axis=1)
        bad = ((o + a.margin < d) | (d > a.drop_px)) & ~np.isnan(d)
        for t in np.flatnonzero(bad): D['visibilities'][t, s] = 0; drop.append([int(t), s])
    np.savez(f'{dst}/{c}.npz', **D); rep[c] = drop; print(c, 'dropped [frame, slot]:', drop)
json.dump(dict(margin=a.margin, drop_px=a.drop_px, dropped=rep), open(f'{dst}/drop_slots.json', 'w'), indent=1)
for stage in ('ma_cap', 'ma_masks'):
    s_, d_ = f'{M}/output/{stage}/{a.tag}/{a.ds}/{a.take}', f'{M}/output/{stage}/{a.out_tag}/{a.ds}/{a.take}'
    if os.path.lexists(d_): (os.remove(d_) if os.path.islink(d_) else shutil.rmtree(d_))
    os.makedirs(os.path.dirname(d_), exist_ok=True)
    if stage == 'ma_masks': os.symlink(s_, d_)
    else: shutil.copytree(s_, d_)
print('wrote', dst)
