"""Test refs: start/goal variants with the DEMO's joints (no IK arm motion); the bottle path / start / goal stay the variant's.
  python results/demo_arms_refs.py <demo_dir> <take> <variants_dir> <out_dir>"""
import sys, os, glob, shutil, numpy as np
demo, take, src, dst = sys.argv[1:5]
for k in (0, 1):
  q0 = np.load(f'{demo}/a{k}/{take}.npz')['joint_pos']; os.makedirs(f'{dst}/a{k}', exist_ok=True)
  for f in glob.glob(f'{src}/a{k}/*.npz'):
    d = dict(np.load(f, allow_pickle=True)); d['joint_pos'] = q0.copy(); np.savez(f'{dst}/a{k}/{os.path.basename(f)}', **d)
shutil.copy(f'{src}/variants.json', f'{dst}/variants.json'); print('wrote', dst)
