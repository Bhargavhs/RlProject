"""Stage-3 trajectory refinement for the tracked box (smoothness + rest-phase floor support).

Jointly optimises all per-frame poses: stay close to the per-frame multi-view fits (weighted by their
silhouette confidence), minimise translational and rotational acceleration, and while the box rests on
the floor keep it upright with its bottom on z=0. Hand-contact terms (SMPL-X) are evaluated afterwards
(eval only for now).
Usage: python refine_traj.py --traj <box_traj.npz> --out <box_traj_refined.npz>
       [--check_views videos calib box_masks actor_masks]  (re-scores silhouette IoU after refinement)
"""
import argparse, os, sys, numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation as Rot

SIG_T, SIG_R = 0.01, np.radians(1.5)     # per-frame measurement std at full confidence (m, rad)
ACC_T, ACC_R = 0.002, np.radians(0.4)    # std of per-frame 2nd difference (m, rad) at 30 fps
REST_Z_SIG, REST_TILT_SIG = 0.002, np.radians(0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--traj', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--check_views', nargs=4, default=None)
    a = ap.parse_args()
    d = dict(np.load(a.traj, allow_pickle=True)); T = d['T_world_obj']; n = len(T); dims = d['dims']; h2 = dims[2] / 2
    Rm = T[:, :3, :3]; tm = T[:, :3, 3]
    # confidence from occlusion-aware IoU, weighted by per-view visibility
    w = d['vis_weight']; iou = d['iou']
    conf = np.clip((w * iou).sum(1) / np.maximum(w.sum(1), 1e-6), 0.05, 1.0) ** 4
    # rest detection: lowest face near the floor and slow (box may rest on ANY face)
    half = np.array(dims) / 2
    vax = np.abs(Rm[:, 2, :]).argmax(1)                      # which box axis is (closest to) vertical, per frame
    hv = half[vax]                                            # half-extent along it
    speed = np.r_[0, np.linalg.norm(np.diff(tm, axis=0), axis=1)] * 30
    rest = (tm[:, 2] - hv < 0.04) & (np.convolve(speed, np.ones(9) / 9, 'same') < 0.08)
    print(f'rest faces (vertical box axis) at start/end: {vax[0]}/{vax[-1]}')
    print(f'rest frames: {rest.sum()} (first {np.where(rest)[0][:3].tolist()} ... last {np.where(rest)[0][-3:].tolist()})')

    def unpack(x):
        x = x.reshape(n, 6); return x[:, :3], x[:, 3:]

    def rot(dr): return Rot.from_rotvec(dr).as_matrix() @ Rm      # (n,3,3), correction on the left (world frame)

    def resid(x):
        dr, t = unpack(x); R = rot(dr); r = []
        r.append((np.sqrt(conf)[:, None] * dr / SIG_R).ravel())
        r.append((np.sqrt(conf)[:, None] * (t - tm) / SIG_T).ravel())
        r.append(((t[2:] - 2 * t[1:-1] + t[:-2]) / ACC_T).ravel())
        rel = Rot.from_matrix(np.einsum('nji,njk->nik', R[:-1], R[1:])).as_rotvec()   # body-frame increments
        r.append(((rel[1:] - rel[:-1]) / ACC_R).ravel())
        vert = R[np.arange(n), :, vax]                                                 # vertical box axis in world
        r.append(np.where(rest, (t[:, 2] - hv) / REST_Z_SIG, 0))
        r.append(np.where(rest[:, None], vert[:, :2] / REST_TILT_SIG, 0).ravel())
        return np.concatenate(r)

    m = len(resid(np.r_[np.zeros((n, 3)), tm].ravel() if False else np.c_[np.zeros((n, 3)), tm].ravel()))
    S = lil_matrix((m, 6 * n), dtype=int); row = 0
    for blk in range(2):
        for f in range(n):
            for k in range(3): S[row, 6 * f + 3 * blk + k] = 1; row += 1
    for f in range(1, n - 1):
        for k in range(3):
            for g in (f - 1, f, f + 1): S[row, 6 * g + 3 + k] = 1
            row += 1
    for f in range(1, n - 1):
        for k in range(3):
            for g in (f - 1, f, f + 1): S[row, 6 * g:6 * g + 3] = 1
            row += 1
    for f in range(n): S[row, 6 * f + 5] = 1; S[row, 6 * f:6 * f + 3] = 1; row += 1
    for f in range(n):
        for k in range(2): S[row, 6 * f:6 * f + 3] = 1; row += 1
    x0 = np.c_[np.zeros((n, 3)), tm].ravel()
    sol = least_squares(resid, x0, jac_sparsity=S, loss='soft_l1', f_scale=3.0, x_scale='jac', max_nfev=100)
    dr, t = unpack(sol.x); R = rot(dr)
    Tn = np.tile(np.eye(4), (n, 1, 1)); Tn[:, :3, :3] = R; Tn[:, :3, 3] = t

    def stats(T_, lab):
        v = np.linalg.norm(np.diff(T_[:, :3, 3], axis=0), axis=1) * 30
        acc = np.linalg.norm(np.diff(T_[:, :3, 3], 2, axis=0), axis=1) * 900
        wv = np.array([np.linalg.norm(Rot.from_matrix(T_[i, :3, :3].T @ T_[i + 1, :3, :3]).as_rotvec()) for i in range(n - 1)]) * 30
        print(f'[{lab}] speed max {v.max():.2f} m/s, accel p95 {np.percentile(acc, 95):.1f} max {acc.max():.1f} m/s^2, '
              f'ang speed max {np.degrees(wv.max()):.0f} deg/s, z start/end {T_[0, 2, 3]:.3f}/{T_[-1, 2, 3]:.3f}')
    stats(T, 'per-frame'); stats(Tn, 'refined')
    print(f'mean |correction|: {np.linalg.norm(t - tm, axis=1).mean() * 100:.1f} cm, {np.degrees(np.linalg.norm(dr, axis=1)).mean():.2f} deg')

    out = dict(d); out['T_world_obj'] = Tn; out['pos'] = t
    q = Rot.from_matrix(R).as_quat(); out['quat_wxyz'] = np.c_[q[:, 3], q[:, :3]]; out['rest'] = rest; out['conf'] = conf
    if a.check_views:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from track_box import Views, corners_local
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'id_repair')); from repair_mask_ids import load_calib
        videos, calib, bm, am = a.check_views; views = Views(load_calib(calib), bm, am, n); loc = corners_local(dims)
        iou2 = np.stack([views.ious(f, loc @ R[f].T + t[f]) for f in range(n)])
        print(f'mean IoU per cam: per-frame {iou.mean(0).round(3)} -> refined {iou2.mean(0).round(3)}')
        out['iou'] = iou2
    np.savez(a.out, **out); print('wrote', a.out)


if __name__ == '__main__':
    main()
