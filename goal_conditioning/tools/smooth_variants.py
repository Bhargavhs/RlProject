"""Low-pass the IK corrections of start/goal variants (tools/make_goal_variants.py): joint_pos = demo + gauss(variant - demo, SIGMA
frames). Per-frame IK left small frame-to-frame jumps in the arm (2026-12-07: giver arm acceleration p99 75 rad/s^2 vs 13.5 in
the demo). The demo's own motion is untouched; only the correction is smoothed.
  python tools/smooth_variants.py <demo_ref_dir> <take> <variants_dir> <out_dir> [--sigma 4]"""
import argparse, glob, json, os, shutil, numpy as np
from scipy.ndimage import gaussian_filter1d
ap = argparse.ArgumentParser(); ap.add_argument('demo'); ap.add_argument('take'); ap.add_argument('src'); ap.add_argument('dst'); ap.add_argument('--sigma', type=float, default=4.0); a = ap.parse_args()
os.makedirs(f'{a.dst}/a0', exist_ok=True); os.makedirs(f'{a.dst}/a1', exist_ok=True)
for k in (0, 1):
  q0 = np.load(f'{a.demo}/a{k}/{a.take}.npz')['joint_pos']
  for f in sorted(glob.glob(f'{a.src}/a{k}/*.npz')):
    d = dict(np.load(f, allow_pickle=True)); dq = d['joint_pos'] - q0
    d['joint_pos'] = (q0 + gaussian_filter1d(dq, a.sigma, axis=0, mode='nearest')).astype(d['joint_pos'].dtype)
    np.savez(f'{a.dst}/a{k}/{os.path.basename(f)}', **d)
shutil.copy(f'{a.src}/variants.json', f'{a.dst}/variants.json')
print('smoothed', len(glob.glob(f'{a.dst}/a0/*.npz')), 'variants ->', a.dst)
