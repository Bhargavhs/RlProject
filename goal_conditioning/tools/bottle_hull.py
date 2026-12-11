"""Convex collision hull of the scanned olive bottle (2026-12-06): the scan's radius profile (max radius per height band,
monotone non-increasing above the widest band so the hull is the revolved profile) revolved with SEG segments, scaled by the
scene scale, centred on the bottle's mid-height (the object frame of the cylinder references: origin at the centre, z = axis).
  python tools/bottle_hull.py data/object_meshes/olive_bottle.obj data/object_meshes/olive_bottle_hull_s0828.npz --scale 0.828"""
import argparse, numpy as np, trimesh
ap = argparse.ArgumentParser(); ap.add_argument('obj'); ap.add_argument('out'); ap.add_argument('--scale', type=float, default=0.828)
ap.add_argument('--bands', type=int, default=20); ap.add_argument('--seg', type=int, default=16); a = ap.parse_args()
V = np.array([l.split()[1:4] for l in open(a.obj) if l.startswith('v ')], float)
V[:, :2] -= V[:, :2].mean(0); z0, z1 = V[:, 2].min(), V[:, 2].max(); H = z1 - z0
r = np.hypot(V[:, 0], V[:, 1]); edges = np.linspace(z0, z1, a.bands + 1)
prof = []
for i in range(a.bands):
  s = (V[:, 2] >= edges[i]) & (V[:, 2] <= edges[i + 1]); prof.append(r[s].max())
prof = np.array(prof); k = int(prof.argmax()); prof[k:] = np.maximum.accumulate(prof[k:][::-1])[::-1]  # non-increasing above the widest band
prof[:k] = prof[k]  # straight below the widest band (the base edge is rounded in the scan; a flat base sits stably)
zs = np.concatenate(([edges[0]], np.repeat(edges[1:-1], 2), [edges[-1]])); rs = np.repeat(prof, 2)  # each band: a straight wall
th = np.linspace(0, 2 * np.pi, a.seg, endpoint=False)
P = np.concatenate([np.stack((rr * np.cos(th), rr * np.sin(th), np.full_like(th, zz)), -1) for zz, rr in zip(zs, rs)])
hull = trimesh.convex.convex_hull(P)
hull.apply_translation((0, 0, -(z0 + H / 2))); hull.apply_scale(a.scale)
pz = np.concatenate(([-1.0], ((edges[:-1] + edges[1:]) / 2 - z0) / (H / 2) - 1, [1.0])); pr = np.concatenate((prof[:1], prof, prof[-1:])) / prof.max()
np.savez(a.out, verts=np.asarray(hull.vertices, np.float32), faces=np.asarray(hull.faces, np.int32), scale=a.scale, prof_z=pz.astype(np.float32), prof_r=pr.astype(np.float32),
         radius=float(prof.max() * a.scale), half_height=float(H / 2 * a.scale))
e = hull.bounds
print(f'{a.out}: {len(hull.vertices)} verts, {len(hull.faces)} faces, radius {prof.max()*a.scale*100:.2f} cm, height {H*a.scale*100:.1f} cm, '
      f'bounds {np.round(e*100,2).tolist()} cm, volume {hull.volume*1e6:.0f} cm3 (cylinder {np.pi*(prof.max()*a.scale)**2*H*a.scale*1e6:.0f})')
for zz in np.linspace(-H / 2, H / 2, 9) * a.scale:
  print(f'   z {zz*100:+6.1f} cm  radius {np.interp(zz / a.scale + z0 + H / 2, (edges[:-1] + edges[1:]) / 2, prof) * a.scale * 100:.2f} cm')
