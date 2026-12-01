"""Multi-view silhouette tracker for a known metric cuboid (stage 1 + 2 of the box-tracking plan).

Per frame t, find T_world_obj(t) maximising occlusion-aware silhouette IoU over all calibrated views:
  - observed box mask B (SAM2 video), actor masks P (MaMMA, ID-repaired)
  - pixels in P but not in B are UNKNOWN (box may be hidden behind a person/hand) and are ignored
  - rendered silhouette = convex hull of projected cuboid corners (exact for convex objects)
Candidates per frame (CARI4D-style hypothesis selection, multi-view): previous pose, constant-velocity
prediction, and on poor fit a multi-start over 90/180 deg rotations; each refined with Nelder-Mead.
Selection score = silhouette cost + rotation/translation smoothness prior + floor penalty. Runs forward
then backward and keeps, per frame, the pass with the lower cost.
Outputs <out>/box_traj.npz: T_world_obj (N,4,4), pos (N,3), quat_wxyz (N,4), iou (N,ncam), cost (N,)

Usage: python track_box.py --videos D --calib Y --box_spec J --rest_pose R --box_masks D --actor_masks D --out D
"""
import argparse, glob, json, os, sys, cv2, numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'id_repair')); from repair_mask_ids import load_calib

S = 0.5                       # working resolution scale
H, W = int(720 * S), int(1280 * S)
LAM_ROT, LAM_T, LAM_FLOOR = 0.02, 2.0, 50.0   # per rad^2, per m^2 (vs prediction), per m below floor
MIN_VIS_PX = 150              # below this many visible box pixels a view gets ~no weight


def corners_local(dims):
    L, Wd, Hh = dims
    return np.array([[sx * L / 2, sy * Wd / 2, sz * Hh / 2] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])


class Views:
    def __init__(self, cams, box_dir, actor_dir, n):
        self.cams = cams; self.names = sorted(cams); self.n = n
        self.P = {}
        for c in self.names:
            K = cams[c]['K'].copy(); K[:2] *= S
            self.P[c] = (K, cams[c]['R'], cams[c]['C'])
        self.B, self.V, self.nb, self.w = {}, {}, {}, {}
        for c in self.names:
            Bs, Vs = [], []
            for f in range(n):
                b = cv2.imread(f'{box_dir}/{c}/{f:04d}.png', 0); b = cv2.resize(b, (W, H), interpolation=cv2.INTER_NEAREST) > 0
                occ = np.zeros((720, 1280), np.uint8)
                for p in glob.glob(f'{actor_dir}/{c}/masks/mask_{f:04d}_*.png'): occ |= (cv2.imread(p, 0) > 0).astype(np.uint8)
                occ = cv2.resize(cv2.dilate(occ, np.ones((7, 7), np.uint8)), (W, H), interpolation=cv2.INTER_NEAREST) > 0
                Bs.append(b); Vs.append(b | ~occ)
            self.B[c] = np.stack(Bs); self.V[c] = np.stack(Vs)
            self.nb[c] = self.B[c].reshape(n, -1).sum(1)
            self.w[c] = np.clip(self.nb[c] / MIN_VIS_PX, 0, 1)

    def tri_centroid(self, f, min_px=150):
        """Least-squares intersection of rays through the box-mask centroids (views with enough visible mask)."""
        A = np.zeros((3, 3)); b = np.zeros(3); k = 0
        for c in self.names:
            m = self.B[c][f]
            if m.sum() < min_px or self.w[c][f] == 0: continue
            ys, xs = np.nonzero(m); K, R, C = self.P[c]
            d = R @ np.linalg.solve(K, [xs.mean(), ys.mean(), 1.0]); d /= np.linalg.norm(d)
            Pm = np.eye(3) - np.outer(d, d); A += Pm; b += Pm @ C; k += 1
        return np.linalg.solve(A, b) if k >= 2 else None

    def render(self, c, X):
        K, R, C = self.P[c]; Xc = (X - C) @ R
        if (Xc[:, 2] < 0.1).any(): return None
        u = Xc @ K.T; u = u[:, :2] / u[:, 2:]
        m = np.zeros((H, W), np.uint8); cv2.fillConvexPoly(m, cv2.convexHull(u.astype(np.float32)).astype(np.int32), 1)
        return m.astype(bool)

    def ious(self, f, X):
        out = []
        for c in self.names:
            r = self.render(c, X)
            if r is None: out.append(0.0); continue
            v = self.V[c][f]; b = self.B[c][f]; i = (r & b).sum(); u = ((r & v) | b).sum()
            out.append(i / u if u else 0.0)
        return np.array(out)

    def sil_cost(self, f, X):
        w = np.array([self.w[c][f] for c in self.names]); io = self.ious(f, X)
        return (w * (1 - io)).sum() / max(w.sum(), 1e-6), io


def pose_from(x, R_ref):
    return Rot.from_rotvec(x[:3]).as_matrix() @ R_ref, x[3:6]


def make_T(R, t):
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t; return T


def geodesic(R1, R2):
    return np.linalg.norm(Rot.from_matrix(R1.T @ R2).as_rotvec())


def level(R):
    """Closest 'box lying flat' rotation: keep the heading of the box x-axis, zero roll/pitch."""
    x = R[:, 0].copy(); x[2] = 0
    if np.linalg.norm(x) < 1e-6: x = np.array([1.0, 0, 0])
    yaw = np.arctan2(x[1], x[0]); return Rot.from_euler('z', yaw).as_matrix()


BOX_SYM = [np.eye(3)] + [Rot.from_euler(ax, 180, degrees=True).as_matrix() for ax in 'xyz']


def fit_rest(views, loc, h2, frames, T_guess):
    """Upright, floor-resting pose (x, y, yaw) fitted to the given frames' masks."""
    def cost(p):
        X = loc @ Rot.from_euler('z', p[2]).as_matrix().T + [p[0], p[1], h2]
        return np.mean([views.sil_cost(f, X)[0] for f in frames])
    yaw0 = Rot.from_matrix(level(T_guess[:3, :3])).as_euler('xyz')[2]; best = None
    starts = [T_guess[:2, 3]]
    tc = views.tri_centroid(frames[-1])
    if tc is not None: starts.append(tc[:2])
    for xy0, dy in [(s_, d_) for s_ in starts for d_ in np.radians([0, 45, 90, 135])]:
        r = minimize(cost, [xy0[0], xy0[1], yaw0 + dy], method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-6, maxiter=800))
        if best is None or r.fun < best.fun: best = r
    x, y, yaw = best.x; return make_T(Rot.from_euler('z', yaw).as_matrix(), [x, y, h2]), best.fun


def track(views, loc, T_init, order, T_prev_hint=None):
    n = views.n; Ts = {}; costs = {}; ious = {}
    prev = T_init; prev2 = T_init
    SYM = [np.eye(3)] + [Rot.from_euler(ax, a, degrees=True).as_matrix() for ax in 'xyz' for a in (90, 180, -90)]
    for k, f in enumerate(order):
        # constant-velocity prediction
        dR = prev[:3, :3] @ prev2[:3, :3].T; dR = Rot.from_rotvec(0.5 * Rot.from_matrix(dR).as_rotvec()).as_matrix()  # damped
        pred = make_T(dR @ prev[:3, :3], prev[:3, 3] + 0.8 * (prev[:3, 3] - prev2[:3, 3]))

        def full_cost(x, R_ref):
            R, t = pose_from(x, R_ref); X = loc @ R.T + t
            sc, _ = views.sil_cost(f, X)
            prior = LAM_ROT * geodesic(R, prev[:3, :3]) ** 2 + LAM_T * min(np.sum((t - pred[:3, 3]) ** 2), 0.01)
            floor = LAM_FLOOR * max(0.0, -X[:, 2].min())
            return sc + prior + floor

        cands = [prev, pred, make_T(level(prev[:3, :3]), prev[:3, 3]), make_T(level(pred[:3, :3]), pred[:3, 3])]
        tc = views.tri_centroid(f)   # global position cue: re-acquires after the track slides along one camera's ray
        if tc is not None and np.linalg.norm(tc - pred[:3, 3]) > 0.05:
            cands += [make_T(prev[:3, :3], tc), make_T(level(prev[:3, :3]), tc)]
        best = None
        for T0 in cands:
            r = minimize(full_cost, np.r_[np.zeros(3), T0[:3, 3]], args=(T0[:3, :3],), method='Nelder-Mead',
                         options=dict(xatol=1e-4, fatol=1e-5, maxiter=600, initial_simplex=None))
            if best is None or r.fun < best[0]: best = (r.fun, r.x, T0[:3, :3])
        R, t = pose_from(best[1], best[2]); sc, io = views.sil_cost(f, loc @ R.T + t)
        if sc > 0.25 and k > 0:   # poor fit: multi-start re-acquisition around the prediction
            for Sx in SYM[1:]:
                R0 = pred[:3, :3] @ Sx
                r = minimize(full_cost, np.r_[np.zeros(3), pred[:3, 3]], args=(R0,), method='Nelder-Mead',
                             options=dict(xatol=1e-4, fatol=1e-5, maxiter=600))
                if r.fun < best[0]: best = (r.fun, r.x, R0)
            R, t = pose_from(best[1], best[2]); sc, io = views.sil_cost(f, loc @ R.T + t)
        T = make_T(R, t); Ts[f] = T; costs[f] = best[0]; ious[f] = io
        prev2, prev = prev, T
    return Ts, costs, ious


def main():
    ap = argparse.ArgumentParser()
    for k in ('videos', 'calib', 'box_spec', 'rest_pose', 'box_masks', 'actor_masks', 'out'): ap.add_argument('--' + k, required=True)
    ap.add_argument('--use_cams', nargs='*', default=None, help='fit with only these cams (others still scored)')
    ap.add_argument('--out_name', default='box_traj.npz')
    ap.add_argument('--end_pose', default=None, help='optional npz with T_world_obj for the last frame (backward pass init)')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    cams = load_calib(a.calib); dims = json.load(open(a.box_spec))['dims_m']; loc = corners_local(dims)
    n = len(glob.glob(f'{a.box_masks}/{sorted(cams)[0]}/*.png'))
    views = Views(cams, a.box_masks, a.actor_masks, n)
    if a.use_cams:
        for c in views.names:
            if c not in a.use_cams: views.w[c] = np.zeros_like(views.w[c])
    T0 = np.load(a.rest_pose)['T_world_obj']
    Tf, cf, iof = track(views, loc, T0, range(n))
    # backward pass from an independent end anchor: upright floor rest pose fitted to the last frames
    h2 = dims[2] / 2
    if a.end_pose:
        Te = np.load(a.end_pose)['T_world_obj']
    else:
        Te, ce = fit_rest(views, loc, h2, list(range(max(0, n - 5), n)), Tf[n - 1])
        if ce > cf[n - 1] + 0.05: Te = Tf[n - 1]    # box not at rest at the end: fall back
        print(f'end anchor: rest-fit cost {ce:.3f} vs forward last-frame cost {cf[n - 1]:.3f}')
    Tb, cb, iob = track(views, loc, Te, range(n - 1, -1, -1))
    # single switch frame k: forward for f < k, backward for f >= k (minimises total cost, no flicker)
    cfa = np.array([cf[f] for f in range(n)]); cba = np.array([cb[f] for f in range(n)])
    tot = np.array([cfa[:k].sum() + cba[k:].sum() for k in range(n + 1)]); k = int(np.argmin(tot))
    if 0 < k < n:   # align backward poses to the forward pass's symmetric-equivalent orientation at the switch
        Rf = Tf[k - 1][:3, :3]; S = min(BOX_SYM, key=lambda S_: geodesic(Rf, Tb[k][:3, :3] @ S_))
        for f in range(n): Tb[f] = make_T(Tb[f][:3, :3] @ S, Tb[f][:3, 3])
    T = np.stack([Tf[f] if f < k else Tb[f] for f in range(n)]); cost = np.where(np.arange(n) < k, cfa, cba)
    iou = np.stack([iof[f] if f < k else iob[f] for f in range(n)]); src = (np.arange(n) >= k).astype(int)
    print(f'switch frame {k} (forward cost sum {cfa.sum():.2f}, backward {cba.sum():.2f}, combined {tot[k]:.2f})')
    q = Rot.from_matrix(T[:, :3, :3]).as_quat(); q_wxyz = np.c_[q[:, 3], q[:, :3]]
    np.savez(f'{a.out}/{a.out_name}', T_world_obj=T, pos=T[:, :3, 3], quat_wxyz=q_wxyz, iou=iou, cost=cost, from_backward=src,
             vis_weight=np.stack([views.w[c] for c in views.names], 1), cam_names=views.names, dims=dims)
    print(f'frames {n}: mean IoU per cam {iou.mean(0).round(3)}, frames with weighted-cost>0.25: {(cost > 0.25).sum()}, '
          f'backward-pass frames used: {src.sum()}')
    print(f'height range {T[:, 2, 3].min():.3f}..{T[:, 2, 3].max():.3f} m, travel {np.linalg.norm(T[-1, :3, 3] - T[0, :3, 3]):.2f} m')


if __name__ == '__main__':
    main()
