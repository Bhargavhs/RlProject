"""Stage 1: per-frame multi-view silhouette fit of the (axisymmetric) bottle.

Bottle masks = teal colour pixels (bt_common.teal_mask) in a region around the stage-0 detection; occluders = MaMMA
actor masks (dilated). Pose = centre + axis direction (5 DoF; spin about the axis is unobservable and kept fixed).
Silhouette = convex hull of the projected axisymmetric profile (bt_common.silhouette_points), exact for a convex body.
Per frame: candidates (previous, constant velocity, detection centre; each with the previous / upright axis) refined
by Nelder-Mead on occlusion-aware IoU (pixels in an actor mask but not teal are unknown) + motion priors.
Output <take>/bottle_track_raw.npz: T_world_obj (N,4,4) mesh frame (origin at the base, +z = axis to the lid),
centre (N,3), axis (N,3), iou (N,3), vis_weight (N,3), cost (N,)
With --masks sam2 the bottle masks are the stage-2 SAM2 masks (<take>/sam2_masks) and the output is bottle_track_sam2.npz.
Usage: python track_bottle.py take_XX [--masks colour|sam2]
"""
import sys, os, glob, cv2, numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as Rot
from bt_common import *

import argparse
ap = argparse.ArgumentParser(); ap.add_argument('take'); ap.add_argument('--masks', default='colour', choices=['colour', 'sam2'])
A = ap.parse_args(); take = A.take; out = f'{OUT}/{take}'
OUT_NAME = 'bottle_track_raw.npz' if A.masks == 'colour' else 'bottle_track_sam2.npz'
cams = load_calib(CALIB); D = np.load(f'{out}/detect.npz'); Xd = D['X'].copy(); N = len(Xd)
HZ = HALF_LEN                                      # mesh z of the bottle's mid-height (centre)
P = silhouette_points() - [0, 0, HZ]             # profile points relative to the centre (axis = local z)
MIN_VIS_PX = 300
LAM_T, LAM_R, LAM_DET, LAM_FLOOR = 4.0, 0.05, 1.0, 50.0

# fill detection gaps by interpolation (ROI centres)
ok = ~np.isnan(Xd[:, 0]); idx = np.arange(N)
Xi = np.stack([np.interp(idx, idx[ok], Xd[ok, k]) for k in range(3)], 1)


def R_from_axis(a, R_prev):
    """Minimal rotation taking R_prev's z-axis to a, applied to R_prev (keeps the spin continuous)."""
    z = R_prev[:, 2]; v = np.cross(z, a); s = np.linalg.norm(v); cth = np.clip(z @ a, -1, 1)
    if s < 1e-9: return R_prev.copy()
    return Rot.from_rotvec(v / s * np.arctan2(s, cth)).as_matrix() @ R_prev


class Views:
    def __init__(self):
        caps = {c: cv2.VideoCapture(f'{UND}/{take}/{c}.mp4') for c in CAMS}
        self.roi, self.B, self.V, self.nb = {c: [] for c in CAMS}, {c: [] for c in CAMS}, {c: [] for c in CAMS}, {c: np.zeros(N) for c in CAMS}
        for f in range(N):
            for c in CAMS:
                ok_, im = caps[c].read(); assert ok_
                u, depth = project(cams[c], Xi[f]); hs = int(np.clip(0.55 * cams[c]['K'][0, 0] / depth, 60, 400))  # ~0.55 m box half size
                x0, y0 = int(u[0]) - hs, int(u[1]) - hs; x1, y1 = x0 + 2 * hs, y0 + 2 * hs
                X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(IMG_W, x1), min(IMG_H, y1)
                b = np.zeros((2 * hs, 2 * hs), bool); occ = np.zeros((2 * hs, 2 * hs), np.uint8)
                if X1 > X0 and Y1 > Y0:
                    if A.masks == 'colour': b[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0] = teal_mask(im[Y0:Y1, X0:X1])
                    else: b[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0] = cv2.imread(f'{out}/sam2_masks/{c}/{f:04d}.png', 0)[Y0:Y1, X0:X1] > 0
                    for p in glob.glob(f'{ACTOR_MASKS}/{take}/{c}/masks/mask_{f:04d}_*.png'):
                        occ[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0] |= (cv2.imread(p, 0)[Y0:Y1, X0:X1] > 0).astype(np.uint8)
                # keep teal components of a plausible size; drop tiny specks
                n, lab, st, _ = cv2.connectedComponentsWithStats(b.astype(np.uint8))
                keep = np.zeros(n, bool); keep[1:] = st[1:, 4] >= 15; b = keep[lab]
                occ = cv2.dilate(occ, np.ones((9, 9), np.uint8)) > 0
                outside = np.ones_like(b); outside[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0] = False   # off-image = unknown
                self.roi[c].append((x0, y0, 2 * hs)); self.B[c].append(b); self.V[c].append(b | ~(occ | outside))
                self.nb[c][f] = b.sum()
        self.w = {c: np.clip(self.nb[c] / MIN_VIS_PX, 0, 1) for c in CAMS}

    def render(self, c, f, X):
        x0, y0, s = self.roi[c][f]; u, d = project(cams[c], X)
        if (d < 0.2).any(): return None
        m = np.zeros((s, s), np.uint8)
        cv2.fillConvexPoly(m, cv2.convexHull((u - [x0, y0]).astype(np.float32)).astype(np.int32), 1)
        return m.astype(bool)

    def ious(self, f, X):
        out = []
        for c in CAMS:
            r = self.render(c, f, X)
            if r is None: out.append(0.0); continue
            b, v = self.B[c][f], self.V[c][f]; i = (r & b).sum(); u = ((r & v) | b).sum()
            out.append(i / u if u else 0.0)
        return np.array(out)

    def sil_cost(self, f, X):
        w = np.array([self.w[c][f] for c in CAMS]); io = self.ious(f, X)
        return (w * (1 - io)).sum() / max(w.sum(), 1e-6), io


views = Views()
print('visible-px weight per cam (mean):', {c: views.w[c].mean().round(2) for c in CAMS})


def pts(c_, R): return P @ R.T + c_


def tangent_basis(a):
    e1 = np.cross(a, [1, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1, 0]); e1 /= np.linalg.norm(e1)
    return e1, np.cross(a, e1)


R0 = np.eye(3)
cen = np.zeros((N, 3)); Rs = np.zeros((N, 3, 3)); cost = np.zeros(N); iou = np.zeros((N, 3))
prev_c, prev2_c, prev_R = None, None, None
for f in range(N):
    if prev_c is None: pred_c, R_ref = Xi[f], R0
    else: pred_c, R_ref = prev_c + 0.8 * (prev_c - prev2_c), prev_R
    has_det = not np.isnan(Xd[f, 0])

    def full_cost(x, c_ref, R_base):
        a0 = R_base[:, 2]; e1, e2 = tangent_basis(a0)
        a = Rot.from_rotvec(x[3] * e1 + x[4] * e2).apply(a0); R = R_from_axis(a, R_base); c_ = c_ref + x[:3]
        X = pts(c_, R); sc, _ = views.sil_cost(f, X)
        pr = LAM_T * min(np.sum((c_ - pred_c) ** 2), 0.02) + LAM_R * np.arccos(np.clip(a @ R_ref[:, 2], -1, 1)) ** 2
        if has_det: pr += LAM_DET * min(np.sum((c_ - Xd[f]) ** 2), 0.02)
        return sc + pr + LAM_FLOOR * max(0.0, -X[:, 2].min())

    cands = [(pred_c, R_ref), (Xi[f], R_ref), (Xi[f], R0), (pred_c, R0)]
    if prev_c is not None: cands.append((prev_c, prev_R))
    best = None
    for c_ref, R_base in cands:
        r = minimize(full_cost, np.zeros(5), args=(c_ref, R_base), method='Nelder-Mead',
                     options=dict(xatol=2e-4, fatol=1e-5, maxiter=500, initial_simplex=np.vstack([np.zeros(5), np.diag([0.02, 0.02, 0.02, 0.15, 0.15])])))
        if best is None or r.fun < best[0]: best = (r.fun, r.x, c_ref, R_base)
    _, x, c_ref, R_base = best
    a0 = R_base[:, 2]; e1, e2 = tangent_basis(a0); a = Rot.from_rotvec(x[3] * e1 + x[4] * e2).apply(a0)
    R = R_from_axis(a, R_base); c_ = c_ref + x[:3]
    sc, io = views.sil_cost(f, pts(c_, R))
    cen[f], Rs[f], cost[f], iou[f] = c_, R, best[0], io
    prev2_c, prev_c, prev_R = (prev_c if prev_c is not None else c_), c_, R
    if f % 25 == 0: print(f'f{f}: centre {c_.round(3)} tilt {np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))):.1f} deg  IoU {io.round(2)} cost {best[0]:.3f}')

T = np.tile(np.eye(4), (N, 1, 1)); T[:, :3, :3] = Rs; T[:, :3, 3] = cen - Rs[:, :, 2] * HZ
W = np.stack([views.w[c] for c in CAMS], 1)
np.savez(f'{out}/{OUT_NAME}', T_world_obj=T, centre=cen, axis=Rs[:, :, 2], iou=iou, vis_weight=W, cost=cost, hz=HZ)
wi = (W * iou).sum(1) / np.maximum(W.sum(1), 1e-6)
print(f'mean IoU per cam {iou.mean(0).round(3)} (weighted, where visible: '
      f'{[round(float((iou[:, k] * W[:, k]).sum() / max(W[:, k].sum(), 1e-6)), 3) for k in range(3)]}); weighted IoU<0.5 frames: {(wi < 0.5).sum()}')
