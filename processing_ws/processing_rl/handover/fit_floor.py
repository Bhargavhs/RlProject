"""World frame (Z-up, floor z=0) for an RL_Project session from MaMMA ma_2d landmarks.

extrinsics.json only gives camera poses relative to cam_1; there is no gravity / floor. We triangulate
all ma_2d landmarks with a provisional calib (any rigid world), take each person's lowest landmark
per frame (feet), RANSAC a plane through them (people stand on the floor most of the time), and
build T_world_ref: z = plane normal (towards the heads), origin = people's mean position projected
onto the floor, x = cam_1 viewing direction projected onto the floor.
Usage: python fit_floor.py <ma_2d take dir> <provisional calib yaml> <raw session dir> <out T_world_ref.npy>
"""
import os as _rlp_os  # portable paths: see paths.env.example
_RLP_ROOT = _rlp_os.environ.get('RLP_ROOT') or _rlp_os.path.normpath(_rlp_os.path.join(_rlp_os.path.dirname(_rlp_os.path.abspath(__file__)), '../../..'))
import json, os, sys
import numpy as np
sys.path.insert(0, f'{_RLP_ROOT}/processing_ws/processing/id_repair')
from repair_mask_ids import load_calib

d2, calib, raw, out = sys.argv[1:5]
cams = load_calib(calib); names = sorted(cams)
D = {c: np.load(f'{d2}/{c}.npz', allow_pickle=True) for c in names}
L = {c: D[c]['landmarks'] for c in names}; V = {c: D[c]['visibilities'] for c in names}
FC = {c: D[c]['floor_contacts'] for c in names}
P = {c: cams[c]['K'] @ np.c_[cams[c]['R'].T, -cams[c]['R'].T @ cams[c]['C']] for c in names}
B = max(L[c].shape[1] for c in names)
for c in names:  # cams can see fewer bodies (e.g. a bystander out of view): pad as invisible
    pad = B - L[c].shape[1]
    if pad: L[c] = np.concatenate([L[c], np.zeros((L[c].shape[0], pad) + L[c].shape[2:])], 1); \
            V[c] = np.concatenate([V[c], np.zeros((V[c].shape[0], pad) + V[c].shape[2:])], 1); \
            FC[c] = np.concatenate([FC[c], np.zeros((FC[c].shape[0], pad) + FC[c].shape[2:])], 1)
T, _, K, _ = L[names[0]].shape
X = np.full((T, B, K, 3), np.nan); F = np.zeros((T, B, K)); err = []
for t in range(T):
    for b in range(B):
        M = np.stack([V[c][t, b] > 0.5 for c in names])
        for k in np.where(M.sum(0) >= 2)[0]:
            A = []
            for i, c in enumerate(names):
                if M[i, k]: u, v = L[c][t, b, k, :2]; A += [u * P[c][2] - P[c][0], v * P[c][2] - P[c][1]]
            h = np.linalg.svd(np.array(A))[2][-1]; x = h[:3] / h[3]
            e = [np.linalg.norm((P[c] @ h)[:2] / (P[c] @ h)[2] - L[c][t, b, k, :2]) for i, c in enumerate(names) if M[i, k]]
            if max(e) < 15:
                X[t, b, k] = x; F[t, b, k] = np.mean([FC[c][t, b, k] for i, c in enumerate(names) if M[i, k]])
            err += e
print(f'reproj err median {np.median(err):.2f}px p90 {np.percentile(err, 90):.2f}px')
z = X[..., 2]
valid = [(t, b) for t in range(T) for b in range(B) if (~np.isnan(z[t, b])).sum() >= 60]
bodies = np.array([np.nanmean(X[t, b], 0) for t, b in valid])
n = np.array([0, 0, 1.0])  # provisional up; refined below
# Up = robust mean feet->head direction of (mostly standing) people. Plane-fitting the feet alone is
# ill-conditioned here: the two actors stand in ~fixed spots, so foot points form two clusters.
for it in range(5):
    dirs, lows = [], []
    for t, b in valid:
        ok = ~np.isnan(z[t, b]); P_ = X[t, b, ok]; o_ = np.argsort(P_ @ n)
        lo, hi = np.median(P_[o_[:5]], 0), np.median(P_[o_[-5:]], 0)
        d = hi - lo
        if 1.3 < np.linalg.norm(d) < 2.1: dirs.append(d / np.linalg.norm(d)); lows.append(lo)  # standing-ish
    dirs = np.array(dirs)
    keep = dirs @ n > np.cos(np.radians(15))
    n_new = np.median(dirs[keep], 0); n_new /= np.linalg.norm(n_new)
    print(f'iter {it}: {keep.sum()}/{len(dirs)} standing body-frames, up change {np.degrees(np.arccos(np.clip(n_new @ n, -1, 1))):.2f} deg')
    n = n_new
lows = np.array(lows); h = lows @ n
inl = np.abs(h - np.median(h)) < 0.05; c0 = np.median(lows[inl], 0)
print(f'floor inliers {inl.sum()}/{len(lows)}; tilt vs provisional up {np.degrees(np.arccos(abs(n[2]))):.2f} deg; '
      f'inlier spread {np.std((lows[inl] - c0) @ n) * 100:.1f} cm')
# provisional world -> new world
o = np.median(bodies, 0); o = o - ((o - c0) @ n) * n
calib_raw = json.load(open(f'{raw}/extrinsics.json'))
import yaml
from scipy.spatial.transform import Rotation as Rot
cc = yaml.safe_load(open(calib))['cameras']['cam_1']
w, qx, qy, qz = cc['rotation_quaternion']; R1 = Rot.from_quat([qx, qy, qz, w]).as_matrix(); C1 = np.array(cc['translation'])
f = R1[:, 2] - (R1[:, 2] @ n) * n; f /= np.linalg.norm(f)
Rn = np.stack([f, np.cross(n, f), n])
T_new_prov = np.eye(4); T_new_prov[:3, :3] = Rn; T_new_prov[:3, 3] = -Rn @ o
# provisional world <- ref (cam_1 frame): T_prov_ref = T_prov_cam1 @ inv(T_ref_cam1) with T_ref_cam1 = I
T_prov_ref = np.eye(4); T_prov_ref[:3, :3] = R1; T_prov_ref[:3, 3] = C1
T_world_ref = T_new_prov @ T_prov_ref
np.save(out, T_world_ref)
# sanity: heights in new world
Xn = (X.reshape(-1, 3) @ Rn.T - Rn @ o).reshape(X.shape)
for b in range(B):
    zz = Xn[:, b, :, 2]
    lo, hi = np.nanpercentile(zz, 1, axis=1), np.nanpercentile(zz, 99, axis=1)
    print(f'body {b}: foot z median {np.nanmedian(lo):+.3f} m, standing height p90 {np.nanpercentile(hi - lo, 90):.2f} m, '
          f'mean xy {np.nanmean(Xn[:, b, :, :2].reshape(-1, 2), 0).round(2)}')
for c in names:
    Cw = T_world_ref @ np.r_[np.array(calib_raw['cameras'][c]['T_ref_cam'])[:3, 3], 1]
    print(f'{c}: centre in world {Cw[:3].round(2)}')
print('saved', out)
