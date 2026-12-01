"""Refine camera extrinsics by bundle adjustment on MaMMA dense 2D body landmarks.

Correspondences: ma_2d landmark k of body b at frame t, seen in >= 2 cameras (IDs must already be
consistent across cameras, i.e. run on ID-repaired output). Unknowns: per-camera rotation correction
(R = R0 @ exp(w)), per-camera translation delta (tight prior; mocap camera positions are the metric
anchor and fix the gauge), and the 3D landmark points. Robust (Huber) reprojection loss.

The floor is NOT used in the fit: after refinement, foot height ~0 is an independent check.
Optionally (--floor_weight > 0) a floor term pulls predicted floor-contact landmarks to z=0.

Usage: python refine_extrinsics_ba.py --ma_2d <take dir> [--ma_2d <take dir> ...] --calib <yaml> --out <yaml>
"""
import argparse, glob, os, sys, numpy as np, yaml
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'id_repair'))
from repair_mask_ids import load_calib


def load_obs(dirs, cam_names, vis_thr, frame_stride, lm_stride, img_w=1280, img_h=720):
    """-> list of (cam_idx, point_idx, u, v, w), n_points, floor_contact prob per point"""
    obs, pfc, n = [], [], 0
    for d in dirs:
        D = {c: np.load(f'{d}/{c}.npz') for c in cam_names}
        L = {c: D[c]['landmarks'] for c in cam_names}; V = {c: D[c]['visibilities'] for c in cam_names}
        FC = np.mean([D[c]['floor_contacts'] for c in cam_names], 0)
        T, B, K, _ = L[cam_names[0]].shape
        for t in range(0, T, frame_stride):
            for b in range(B):
                for k in range(0, K, lm_stride):
                    seen = [ci for ci, c in enumerate(cam_names) if V[c][t, b, k] > vis_thr and np.isfinite(L[c][t, b, k, :2]).all()
                            and 0 < L[c][t, b, k, 0] < img_w and 0 < L[c][t, b, k, 1] < img_h]
                    if len(seen) < 2: continue
                    for ci in seen:
                        u, v, ls = L[cam_names[ci]][t, b, k]
                        obs.append((ci, n, u, v, 1.0))
                    pfc.append(FC[t, b, k]); n += 1
    return np.array(obs), n, np.array(pfc)


def project(R, C, K, X):
    Xc = (X - C) @ R  # world -> cam: R^T (X - C)
    u = Xc @ K.T
    return u[:, :2] / u[:, 2:3], Xc[:, 2]


def triangulate_all(obs, n, Rs, Cs, Ks):
    """Linear DLT per point."""
    A = [[] for _ in range(n)]
    for ci, pi, u, v, _ in obs:
        ci, pi = int(ci), int(pi)
        P = Ks[ci] @ np.c_[Rs[ci].T, -Rs[ci].T @ Cs[ci]]
        A[pi] += [u * P[2] - P[0], v * P[2] - P[1]]
    X = np.zeros((n, 3))
    for i in range(n):
        _, _, Vt = np.linalg.svd(np.array(A[i])); X[i] = Vt[-1, :3] / Vt[-1, 3]
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ma_2d', action='append', required=True)
    ap.add_argument('--calib', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--vis_thr', type=float, default=0.5)
    ap.add_argument('--img_w', type=int, default=1280); ap.add_argument('--img_h', type=int, default=720)  # RL_Project: 1920 x 1080
    ap.add_argument('--frame_stride', type=int, default=3); ap.add_argument('--lm_stride', type=int, default=4)
    ap.add_argument('--t_sigma', type=float, default=0.02, help='prior std (m) on camera position change')
    ap.add_argument('--fix_translation', action='store_true')
    ap.add_argument('--floor_weight', type=float, default=0.0, help='px-equivalent weight per metre for floor-contact z=0 term')
    a = ap.parse_args()

    cams = load_calib(a.calib); cam_names = sorted(cams); nc = len(cam_names)
    R0 = [cams[c]['R'] for c in cam_names]; C0 = [cams[c]['C'] for c in cam_names]; Ks = [cams[c]['K'] for c in cam_names]
    obs, n, pfc = load_obs(a.ma_2d, cam_names, a.vis_thr, a.frame_stride, a.lm_stride, a.img_w, a.img_h)
    print(f'{n} 3D points, {len(obs)} observations')
    X0 = triangulate_all(obs, n, R0, C0, Ks)
    ci = obs[:, 0].astype(int); pi = obs[:, 1].astype(int); uv = obs[:, 2:4]
    floor_idx = np.where(pfc > 0.5)[0] if a.floor_weight > 0 else np.array([], int)
    ncp = 6 * nc

    def unpack(x):
        w = x[:3 * nc].reshape(nc, 3); dt = x[3 * nc:ncp].reshape(nc, 3); X = x[ncp:].reshape(n, 3)
        Rs = [R0[i] @ Rot.from_rotvec(w[i]).as_matrix() for i in range(nc)]
        Cs = [C0[i] + (0 if a.fix_translation else dt[i]) for i in range(nc)]
        return Rs, Cs, X, dt

    def resid(x):
        Rs, Cs, X, dt = unpack(x); r = np.zeros((len(obs), 2))
        for i in range(nc):
            m = ci == i; p, _ = project(Rs[i], Cs[i], Ks[i], X[pi[m]]); r[m] = p - uv[m]
        out = [r.ravel(), (dt.ravel() / a.t_sigma) * (0 if a.fix_translation else 1)]
        if len(floor_idx): out.append(a.floor_weight * X[floor_idx, 2])
        return np.concatenate(out)

    # variable projection: only camera params are optimised; points are re-triangulated (midpoint LS) each eval
    rays_K = [np.linalg.inv(K) for K in Ks]
    def tri(Rs, Cs):
        A = np.zeros((n, 3, 3)); b = np.zeros((n, 3))
        for i in range(nc):
            m = ci == i; d = (np.c_[uv[m], np.ones(m.sum())] @ rays_K[i].T) @ Rs[i].T
            d /= np.linalg.norm(d, axis=1, keepdims=True); Pm = np.eye(3)[None] - d[:, :, None] * d[:, None, :]
            np.add.at(A, pi[m], Pm); np.add.at(b, pi[m], Pm @ Cs[i])
        return np.linalg.solve(A, b[..., None])[..., 0]
    def cams_of(x):
        w = x[:3 * nc].reshape(nc, 3); dt = x[3 * nc:].reshape(nc, 3) * (0 if a.fix_translation else 1)
        return [R0[i] @ Rot.from_rotvec(w[i]).as_matrix() for i in range(nc)], [C0[i] + dt[i] for i in range(nc)], dt
    def resid_c(x):
        Rs, Cs, dt = cams_of(x); X = tri(Rs, Cs); r = np.zeros((len(obs), 2))
        for i in range(nc):
            m = ci == i; p, _ = project(Rs[i], Cs[i], Ks[i], X[pi[m]]); r[m] = p - uv[m]
        out = [r.ravel(), dt.ravel() / a.t_sigma]
        if len(floor_idx): out.append(a.floor_weight * X[floor_idx, 2])
        return np.concatenate(out)
    x0 = np.zeros(ncp)
    r0 = resid_c(x0)[:2 * len(obs)].reshape(-1, 2)
    sol = least_squares(resid_c, x0, loss='huber', f_scale=4.0, diff_step=1e-6, max_nfev=500, verbose=1)
    Rs, Cs, dt = cams_of(sol.x); X = tri(Rs, Cs)
    r1 = resid_c(sol.x)[:2 * len(obs)].reshape(-1, 2)
    e0, e1 = np.linalg.norm(r0, axis=1), np.linalg.norm(r1, axis=1)
    print(f'reproj err px: median {np.median(e0):.2f} -> {np.median(e1):.2f}, p90 {np.percentile(e0, 90):.2f} -> {np.percentile(e1, 90):.2f}')
    for i, c in enumerate(cam_names):
        print(f'  {c}: dR = {np.degrees(np.linalg.norm(sol.x[3*i:3*i+3])):.2f} deg (rotvec deg {np.degrees(sol.x[3*i:3*i+3]).round(2)}), '
              f'dC = {np.round(Cs[i] - C0[i], 3)} m, median reproj {np.median(e0[ci == i]):.2f} -> {np.median(e1[ci == i]):.2f} px')

    y = yaml.safe_load(open(a.calib))
    for i, c in enumerate(cam_names):
        x_, y_, z_, w_ = Rot.from_matrix(Rs[i]).as_quat()
        y['cameras'][c]['rotation_quaternion'] = [float(w_), float(x_), float(y_), float(z_)]
        y['cameras'][c]['translation'] = [float(v) for v in Cs[i]]
    y.setdefault('metadata', {})['ba_refinement'] = dict(source_calib=os.path.abspath(a.calib), ma_2d=[os.path.abspath(d) for d in a.ma_2d],
                                                       median_reproj_px=[float(np.median(e0)), float(np.median(e1))],
                                                       t_sigma=a.t_sigma, floor_weight=a.floor_weight, fix_translation=a.fix_translation)
    yaml.safe_dump(y, open(a.out, 'w'), sort_keys=False)
    np.save(os.path.splitext(a.out)[0] + '_points.npy', X)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
