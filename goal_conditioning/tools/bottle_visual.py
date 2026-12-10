"""Render-only copy of the scanned olive bottle (2026-12-06): splits the scan OBJ by material (olive coat / stainless /
cap seam), scales it by the scene scale and centres it on mid-height (the cylinder object frame), writes one OBJ per material
plus the coat texture as PNG (MuJoCo reads PNG). tools/render_handover.py draws these for the simulated bottle.
  python tools/bottle_visual.py data/object_meshes/olive_bottle.obj data/object_meshes/visual_s0828 --scale 0.828"""
import argparse, os, numpy as np
from PIL import Image
ap = argparse.ArgumentParser(); ap.add_argument('obj'); ap.add_argument('out'); ap.add_argument('--scale', type=float, default=0.828); a = ap.parse_args()
V, VT, parts, cur = [], [], {}, None
for l in open(a.obj):
  t = l.split()
  if not t: continue
  if t[0] == 'v': V.append([float(x) for x in t[1:4]])
  elif t[0] == 'vt': VT.append([float(x) for x in t[1:3]])
  elif t[0] == 'usemtl': cur = t[1]; parts.setdefault(cur, [])
  elif t[0] == 'f':
    c = [x.split('/') for x in t[1:]]
    for k in range(1, len(c) - 1): parts[cur].append((c[0], c[k], c[k + 1]))  # fan triangulation
V = np.array(V); V[:, :2] -= V[:, :2].mean(0); z0, z1 = V[:, 2].min(), V[:, 2].max(); V[:, 2] -= (z0 + z1) / 2; V *= a.scale
os.makedirs(a.out, exist_ok=True)
names = {'Olive_powder-coated_steel': 'coat', 'Satin_stainless_steel': 'steel', 'Dark_cap_seam': 'seam'}
for m, tris in parts.items():
  vi = sorted({int(c[0]) for tr in tris for c in tr}); vmap = {v: i + 1 for i, v in enumerate(vi)}
  ti = sorted({int(c[1]) for tr in tris for c in tr if len(c) > 1 and c[1]}); tmap = {v: i + 1 for i, v in enumerate(ti)}
  with open(f'{a.out}/{names[m]}.obj', 'w') as f:
    for v in vi: f.write('v %.6f %.6f %.6f\n' % tuple(V[v - 1]))
    for v in ti: f.write('vt %.6f %.6f\n' % tuple(VT[v - 1]))
    for tr in tris:
      f.write('f ' + ' '.join(f'{vmap[int(c[0])]}/{tmap[int(c[1])]}' if len(c) > 1 and c[1] and ti else f'{vmap[int(c[0])]}' for c in tr) + '\n')
  print(names[m], len(vi), 'verts', len(tris), 'tris', 'uv' if ti else 'no uv')
Image.open(os.path.join(os.path.dirname(a.obj), 'textures/olive_coat.jpg')).convert('RGB').save(f'{a.out}/olive_coat.png')
