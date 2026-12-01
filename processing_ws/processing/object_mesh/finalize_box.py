"""Fit ONE set of box dimensions jointly over several takes (per-take floor rest pose), or, with
--dims_from, fit only the per-take rest pose with fixed dimensions.

Convention (matches SuperMimic HOI `box_half_extents` + `box_quat_w` wxyz):
  object frame origin = box centre; x = long horizontal side, y = short horizontal side, z = up.
Outputs (in --out_dir):
  box_spec.json      dims / half extents / provenance
  box.obj            mesh in the object frame
  rest_pose_<take>.npz   T_world_obj, pos, quat_wxyz at rest (Z-up refined-calib world)
Usage:
  python finalize_box.py --calib C --take take_01:<box_mask_dir>:<actor_mask_dir>:<frames> [--take ...] --out_dir D
  python finalize_box.py --calib C --dims_from D/box_spec.json --take ... --out_dir D
"""
import argparse, glob, json, os, sys, cv2, numpy as np, trimesh
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'id_repair')); from repair_mask_ids import load_calib

H, W = 720, 1280


def load_take(cams, bdir, adir, frames):
    obs, valid, roi = {}, {}, {}
    for c in sorted(cams):
        ms = [cv2.imread(f'{bdir}/{c}_{f:04d}.png', 0) > 0 for f in frames if os.path.exists(f'{bdir}/{c}_{f:04d}.png')]
        ms = [m for m in ms if m.any()]
        if not ms: continue
        # keep only frames where the box is still at its frame-0 rest location (it may already be lifted)
        ms = [m for m in ms if (m & ms[0]).sum() / (m | ms[0]).sum() > 0.7]
        obs[c] = np.mean(ms, 0) > 0.5
        if not obs[c].any(): obs[c] = ms[0]
        occ = np.zeros((H, W), bool)
        for f in frames:
            for p in glob.glob(f'{adir}/{c}/masks/mask_{f:04d}_*.png'): occ |= cv2.imread(p, 0) > 0
        valid[c] = ~cv2.dilate(occ.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        ys, xs = np.nonzero(obs[c]); pad = 80
        roi[c] = (max(0, ys.min() - pad), min(H, ys.max() + pad), max(0, xs.min() - pad), min(W, xs.max() + pad))
    return obs, valid, roi


def corners(x, y, yaw, L, Wd, Ht):
    loc = np.array([[sx * L / 2, sy * Wd / 2, sz * Ht / 2] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    R = Rot.from_euler('z', yaw).as_matrix(); return loc @ R.T + [x, y, Ht / 2]


def take_loss(cams, td, pose, dims):
    obs, valid, roi = td; X = corners(*pose, *dims); L = []
    for c in obs:
        cam = cams[c]; u = ((X - cam['C']) @ cam['R']) @ cam['K'].T; u = u[:, :2] / u[:, 2:]
        r = np.zeros((H, W), np.uint8); cv2.fillConvexPoly(r, cv2.convexHull(u.astype(np.float32)).astype(np.int32), 1)
        y0, y1, x0, x1 = roi[c]; r = r[y0:y1, x0:x1].astype(bool); o = obs[c][y0:y1, x0:x1]; v = valid[c][y0:y1, x0:x1]
        L.append(1 - (r & o & v).sum() / max(1, ((r | o) & v).sum()))
    return np.mean(L), L


def init_pose(cams, td):
    obs = td[0]; A = np.zeros((3, 3)); b = np.zeros(3)
    for c in obs:
        ys, xs = np.nonzero(obs[c]); cam = cams[c]
        d = cam['R'] @ np.linalg.solve(cam['K'], [xs.mean(), ys.mean(), 1]); d /= np.linalg.norm(d)
        P = np.eye(3) - np.outer(d, d); A += P; b += P @ cam['C']
    return np.linalg.solve(A, b)


def fit_pose(cams, td, dims, c0):
    best = None
    for yaw0 in np.radians(np.arange(-90, 90, 10)):  # box symmetric under 180 deg yaw
        r = minimize(lambda p: take_loss(cams, td, p, dims)[0], [c0[0], c0[1], yaw0], method='Nelder-Mead',
                     options=dict(xatol=1e-4, fatol=1e-6, maxiter=800))
        if best is None or r.fun < best.fun: best = r
    return best.x


def take_loss_T(cams, td, T, dims):
    obs, valid, roi = td; L_, W_, H_ = dims
    loc = np.array([[sx * L_ / 2, sy * W_ / 2, sz * H_ / 2] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    X = loc @ T[:3, :3].T + T[:3, 3]; L = []
    for c in obs:
        cam = cams[c]; u = ((X - cam['C']) @ cam['R']) @ cam['K'].T; u = u[:, :2] / u[:, 2:]
        r = np.zeros((H, W), np.uint8); cv2.fillConvexPoly(r, cv2.convexHull(u.astype(np.float32)).astype(np.int32), 1)
        y0, y1, x0, x1 = roi[c]; r = r[y0:y1, x0:x1].astype(bool); o = obs[c][y0:y1, x0:x1]; v = valid[c][y0:y1, x0:x1]
        L.append(1 - (r & o & v).sum() / max(1, ((r | o) & v).sum()))
    return np.mean(L), L, X


def fit_pose6(cams, td, dims, c0):
    """Full 6-DoF fit (box not lying flat, e.g. propped on an edge or held); multi-start over orientations."""
    starts = [Rot.from_euler('xyz', [ax, ay, az], degrees=True) for ax in (0, 45, 90) for ay in (0, 45, 90) for az in (0, 60, 120)]
    def cost(x, R0):
        T = np.eye(4); T[:3, :3] = Rot.from_rotvec(x[:3]).as_matrix() @ R0; T[:3, 3] = x[3:]
        l, _, X = take_loss_T(cams, td, T, dims); return l + 50 * max(0.0, -X[:, 2].min())
    best = None
    for R0 in starts:
        R0m = R0.as_matrix()
        r = minimize(cost, np.r_[np.zeros(3), c0], args=(R0m,), method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-6, maxiter=1500))
        if best is None or r.fun < best[0]: best = (r.fun, r.x, R0m)
    T = np.eye(4); T[:3, :3] = Rot.from_rotvec(best[1][:3]).as_matrix() @ best[2]; T[:3, 3] = best[1][3:]
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--calib', required=True); ap.add_argument('--take', action='append', required=True)
    ap.add_argument('--out_dir', required=True); ap.add_argument('--dims_from')
    a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
    cams = load_calib(a.calib); takes = []
    for t in a.take:
        name, bdir, adir, fr = t.split(':'); takes.append((name, load_take(cams, bdir, adir, [int(f) for f in fr.split(',')])))

    if a.dims_from:
        dims = json.load(open(a.dims_from))['dims_m']
    else:
        # alternate: per-take pose given dims, then dims given poses (dims shared across takes)
        dims = [0.45, 0.33, 0.21]; poses = [None] * len(takes)
        for it in range(4):
            poses = [fit_pose(cams, td, dims, init_pose(cams, td) if poses[i] is None else np.r_[poses[i][:2], 0])
                     if it == 0 else minimize(lambda p: take_loss(cams, td, p, dims)[0], poses[i], method='Nelder-Mead',
                                              options=dict(xatol=1e-5, fatol=1e-7, maxiter=800)).x
                     for i, (_, td) in enumerate(takes)]
            r = minimize(lambda d: np.mean([take_loss(cams, td, poses[i], d)[0] for i, (_, td) in enumerate(takes)]) if min(d) > 0.05 else 2,
                         dims, method='Nelder-Mead', options=dict(xatol=1e-5, fatol=1e-7, maxiter=800))
            dims = list(r.x); print(f'iter {it}: dims {np.round(dims, 4)} mean loss {r.fun:.4f}')
        if dims[1] > dims[0]: dims[0], dims[1] = dims[1], dims[0]  # enforce x = long side (yaw re-fit below)
        spec = dict(name='cardboard_box_26-7-8', dims_m=[float(v) for v in dims], half_extents_m=[float(v / 2) for v in dims],
                    frame='origin at box centre; x=long horizontal side, y=short horizontal side, z=up',
                    fit=dict(calib=os.path.abspath(a.calib), takes=[n for n, _ in takes], method='joint multi-view silhouette cuboid fit'),
                    mass_kg=None)
        json.dump(spec, open(f'{a.out_dir}/box_spec.json', 'w'), indent=2)
        trimesh.creation.box(extents=dims).export(f'{a.out_dir}/box.obj')
        print('box dims (L, W, H) m:', np.round(dims, 4), ' half extents:', np.round(np.array(dims) / 2, 4))

    for name, td in takes:
        c0 = init_pose(cams, td)
        p = fit_pose(cams, td, dims, c0); loss, per = take_loss(cams, td, p, dims)
        yaw = (p[2] + np.pi / 2) % np.pi - np.pi / 2
        T = np.eye(4); T[:3, :3] = Rot.from_euler('z', yaw).as_matrix(); T[:3, 3] = [p[0], p[1], dims[2] / 2]
        upright = True
        if min(1 - np.array(per)) < 0.85:          # not lying flat at the start: full 6-DoF fit
            T6 = fit_pose6(cams, td, dims, c0); l6, per6, _ = take_loss_T(cams, td, T6, dims)
            print(f'{name}: upright fit poor (IoU {np.round(1 - np.array(per), 3)}), 6-DoF fit IoU {np.round(1 - np.array(per6), 3)}')
            if l6 < loss: T, per, upright = T6, per6, False
        q = Rot.from_matrix(T[:3, :3]).as_quat(); q_wxyz = np.r_[q[3], q[:3]]
        np.savez(f'{a.out_dir}/rest_pose_{name}.npz', T_world_obj=T, pos=T[:3, 3], quat_wxyz=q_wxyz, iou_per_cam=1 - np.array(per),
                 upright=upright, cams_used=sorted(td[0]))
        print(f'{name}: centre {T[:3, 3].round(3)}, {"upright yaw %.1f deg" % np.degrees(yaw) if upright else "6-DoF (not flat)"}, '
              f'IoU per cam {np.round(1 - np.array(per), 3)} (cams {sorted(td[0])})')


if __name__ == '__main__':
    main()
