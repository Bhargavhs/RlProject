"""Move whole takes into one table frame, for multi-take training (one fixed static collider set, multi_env.py). Per take a
rigid yaw + xy transform maps its tabletop onto the --like take's (the 180 deg box symmetry is resolved by the residual over
all table boxes); robots' roots, the object (planned and demo paths) and the table move together, so the scene is unchanged
relative to the table. Then the --like take's static boxes are copied in exactly (residuals printed).
  python tools/align_table.py <base_ref_dir> --like take_06 --dirs <clip dir> [...]   (clip names <take>_gNNN / <take>_sNNN)"""
import argparse, glob, os, re, numpy as np
from scipy.spatial.transform import Rotation as Rr
ap = argparse.ArgumentParser(); ap.add_argument('base'); ap.add_argument('--like', default='take_06'); ap.add_argument('--dirs', nargs='+'); a = ap.parse_args()
ref = np.load(f'{a.base}/a0/{a.like}.npz')['static_boxes']
def R_of(q): return Rr.from_quat([q[1], q[2], q[3], q[0]])
def yaw_of(q): m = R_of(q).as_matrix(); return np.arctan2(m[1, 0], m[0, 0])
X = {}
def xform(take):
  if take in X: return X[take]
  st = np.load(f'{a.base}/a0/{take}.npz')['static_boxes']; best = None
  for flip in (0.0, np.pi):
    dy = yaw_of(ref[0, 3:7]) - yaw_of(st[0, 3:7]) + flip; Rz = Rr.from_euler('z', dy)
    t = ref[0, :3] - Rz.apply(st[0, :3]); t[2] = 0.0
    res = np.abs(Rz.apply(st[:, :3]) + t - ref[:, :3]).max()
    if best is None or res < best[0]: best = (res, Rz, t, np.degrees(dy))
  print(f'{take}: yaw {best[3]:7.1f} deg, shift {np.round(best[2][:2]*100,1)} cm, largest table-box mismatch after the move {best[0]*1000:.1f} mm')
  X[take] = best; return best
def qmul(Rz, q):  # (..., 4) wxyz
  s = q.shape; r = (Rz * Rr.from_quat(q.reshape(-1, 4)[:, [1, 2, 3, 0]])).as_quat()[:, [3, 0, 1, 2]]; return r.reshape(s).astype(q.dtype)
for D in a.dirs:
  for f in sorted(glob.glob(f'{D}/a*/*.npz')):
    take = re.match(r'(take_\d+)', os.path.basename(f)).group(1)
    if take == a.like: continue
    res, Rz, t, _ = xform(take)
    d = dict(np.load(f, allow_pickle=True))
    for k in ('body_pos_w', 'box_pos_w', 'box_pos_demo'):
      if k in d: s = d[k].shape; d[k] = (Rz.apply(d[k].reshape(-1, 3)) + t).reshape(s).astype(d[k].dtype)
    for k in ('body_quat_w', 'box_quat_w'):
      if k in d: d[k] = qmul(Rz, d[k])
    d['static_boxes'] = ref.astype(d['static_boxes'].dtype); np.savez(f, **d)
  print(D, 'done')
