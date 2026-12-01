"""Cue 1 (geometry): does the ego view look like it was taken from body_k's head?

For every sampled exo frame of a take and every ego camera X, the YOLO-pose people detected in X's (upright) fisheye
image are turned into unit rays with the KB4 model. Hypothesis "X worn by body_k": the camera centre is
c = head_k + R_torso_k @ d (d = constant head->camera offset in the torso frame, taken from a small grid and chosen per
(camera, hypothesis) over the whole session, so every hypothesis gets the same freedom); the camera ROTATION is free per
frame (MaMMA locks the head). The 3D COCO joints of ALL bodies (the wearer's own limbs too, except joints < 0.35 m from
the camera) give world directions from c. The rotation is solved in closed form (Wahba/Kabsch on unit vectors) from
candidate (detection, body) seeds; detections are assigned to bodies by Hungarian matching on a truncated angular cost,
then the rotation is refit on all matched keypoints and re-matched (2 rounds).

Frame cost = mean over all detected keypoints of min((angle / tau)^2, 1) (unmatched keypoint = 1): 0 = every keypoint
explained, 1 = nothing explained. All hypotheses are scored on the same detections -> directly comparable per frame.

Output: <out>/geometry_frames.npz: per (take, frame, cam): cost[hyp, offset], n_kp, plus offsets.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (COCO_USE, HEAD, SMPLX_COCO, EgoPersons, ego_frame_map, load_cfg, load_take, torso_frame)

TAU = np.deg2rad(8.0)
KP_CONF, BOX_CONF = 0.5, 0.35
OFFSETS = np.array([[f, 0.0, u] for f in (0.0, 0.1, 0.2) for u in (0.0, 0.1, 0.2)])   # [fwd, left, up] m: physical range of a
# forehead/helmet mount relative to the SMPL-X head joint. A wider grid (fwd 0.3, up -0.1) lets WRONG hypotheses absorb
# their error (C/L margin 0.115 -> 0.031, see SESSION_NOTES)
NEAR = 0.35
SIGMA = 0.12         # m, head->camera offset / body-fit error turned into an angle per joint distance
EXPLAIN = 0.6        # a detection counts as explained by a body only if its mean per-kp cost < this
MISS = 0.5            # cost per upper-body joint of an undetected body that should be in view
ROLL_MAX = 40.0       # deg, |camera roll| allowed (upright view)
UPPER = np.array([0, 5, 6, 7, 8, 9, 10])


def upper_visible(Pb, validb, cal, margin=40):
    """number of upper-body joints (camera rays Pb (17, 3)) that project inside the image (< 85 deg off-axis)."""
    p = Pb[UPPER]
    ok = validb[UPPER] & (p[:, 2] > np.cos(np.deg2rad(85)))
    if not ok.any(): return 0
    uv = cal.project(p[ok])
    return int(((uv[:, 0] > margin) & (uv[:, 0] < cal.W - margin) & (uv[:, 1] > margin) & (uv[:, 1] < cal.H - margin)).sum())


def kabsch(a, b):
    """R minimising sum |R a_i - b_i|^2 (a: world dirs, b: camera rays)."""
    H = a.T @ b
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1, 1, d]) @ U.T


def detections(kp, box):
    dets = []
    for p in range(len(box)):
        if box[p, 4] < BOX_CONF: continue
        idx = np.array([j for j in COCO_USE if kp[p, j, 2] > KP_CONF])
        if len(idx) == 0: continue
        dets.append((idx, kp[p, idx, :2], box[p]))
    return dets


def score_frame(rays, idxs, Xw, valid, c, cal, wearer):
    """rays: list of (n_i, 3) camera rays; idxs: list of COCO indices; Xw (B, 17, 3) world joints; valid (B, 17);
    c camera centre; cal: KB4 model (image bounds); wearer: hypothesised wearer body. Returns (cost, (R, match))."""
    B = Xw.shape[0]
    D = Xw - c
    dist = np.linalg.norm(D, axis=-1)
    U = D / np.maximum(dist[..., None], 1e-9)
    valid = valid & (dist > NEAR)
    tol2 = TAU ** 2 + (SIGMA / np.maximum(dist, 0.1)) ** 2       # (B, 17) angular tolerance^2: 5 deg + 8 cm / dist
    n = np.array([len(i) for i in idxs]); N = n.sum(); nd = len(rays)
    best = (np.inf, None)

    def evaluate(R):
        P = U @ R.T                               # (B, 17, 3) predicted camera rays
        E = np.zeros((nd, B))
        perkp = []
        for i, (r, ix) in enumerate(zip(rays, idxs)):
            cosang = np.clip((P[:, ix] * r[None]).sum(-1), -1, 1)     # (B, n_i)
            e = np.minimum(np.arccos(cosang) ** 2 / tol2[:, ix], 1.0)
            e[~valid[:, ix]] = 1.0
            E[i] = e.sum(1); perkp.append(e)
        cost = np.concatenate([E, n[:, None] * np.eye(nd) * EXPLAIN + np.where(np.eye(nd) > 0, 0, 1e6)], 1)
        ri, ci = linear_sum_assignment(cost)
        match = {i: (j if j < B else -1) for i, j in zip(ri, ci)}
        tot = sum(E[i, j] if j >= 0 else n[i] for i, j in match.items())   # unmatched keypoints cost 1 each
        # bodies predicted in view but explaining no detection: each visible upper-body joint costs MISS
        matched = set(match.values())
        for b in range(B):
            if b == wearer or b in matched: continue
            tot += MISS * upper_visible(P[b], valid[b], cal)
        # head-mounted camera: limited roll (camera x axis near horizontal) and not looking up
        roll = np.degrees(np.arcsin(min(1.0, abs(R[0, 2]))))
        if roll > ROLL_MAX or R[2, 2] > 0.5: tot += N
        return tot / N, match, perkp

    seeds = []
    for i, ix in enumerate(idxs):
        for j in range(B):
            if valid[j, ix].sum() >= 2: seeds.append([(i, j)])
    for i1 in range(nd):          # pairs of detections -> pairs of distinct bodies
        for i2 in range(i1 + 1, nd):
            for j1 in range(B):
                for j2 in range(B):
                    if j1 != j2 and valid[j1, idxs[i1]].any() and valid[j2, idxs[i2]].any():
                        seeds.append([(i1, j1), (i2, j2)])
    for seed in seeds:
        A = np.concatenate([U[j, idxs[i][valid[j, idxs[i]]]] for i, j in seed])
        Bv = np.concatenate([rays[i][valid[j, idxs[i]]] for i, j in seed])
        if len(A) < 2: continue
        R = kabsch(A, Bv)
        for _ in range(2):
            s, match, perkp = evaluate(R)
            A, Bv = [], []
            for di, bj in match.items():
                if bj < 0: continue
                good = perkp[di][bj] < 1.0
                A.append(U[bj, idxs[di][good]]); Bv.append(rays[di][good])
            if not A: break
            A, Bv = np.concatenate(A), np.concatenate(Bv)
            if len(A) < 2: break
            R = kabsch(A, Bv)
        s, match, perkp = evaluate(R)
        if s < best[0]: best = (s, (R, match))
    if best[1] is None: return 2.0, None
    return best[0], best[1]


def run(cfg, takes, step, out):
    rows = []
    for take in takes:
        T = load_take(cfg, take)
        J = T['J']                                     # (B, N, 127, 3)
        B, N = J.shape[:2]
        X = J[:, :, SMPLX_COCO]                        # (B, N, 17, 3)
        Rt = torso_frame(J)                            # (B, N, 3, 3)
        heads = J[:, :, HEAD]
        for cam in cfg['ego']:
            EP = EgoPersons(cfg, cam)
            h = ego_frame_map(cfg, take, cam)
            exo_h = h['exo_frames']; ego_h = h['ego_frames']
            for t in range(0, N, step):
                ef = T['exo'][t]
                k = np.searchsorted(exo_h, ef)
                if k >= len(exo_h) or exo_h[k] != ef: continue
                pe = EP.at_raw(int(ego_h[k]))
                if pe is None: continue
                dets = detections(*pe)
                if not dets: continue
                rays = [EP.cal.unproject(uv) for _, uv, _ in dets]
                idxs = [ix for ix, _, _ in dets]
                C = np.ones((B, len(OFFSETS)))
                for hyp in range(B):
                    for oi, d in enumerate(OFFSETS):
                        c = heads[hyp, t] + Rt[hyp, t] @ d
                        C[hyp, oi], _ = score_frame(rays, idxs, X[:, t], np.ones((B, 17), bool), c, EP.cal, hyp)
                rows.append(dict(take=take, t=t, exo=int(ef), cam=cam, ego=int(ego_h[k]), cost=C,
                                 n_kp=int(sum(len(i) for i in idxs)), n_det=len(dets)))
            print(take, cam, sum(1 for r in rows if r['take'] == take and r['cam'] == cam), 'frames', flush=True)
    np.savez(out, take=np.array([r['take'] for r in rows]), t=np.array([r['t'] for r in rows]),
             exo=np.array([r['exo'] for r in rows]), cam=np.array([r['cam'] for r in rows]),
             ego=np.array([r['ego'] for r in rows]), cost=np.stack([r['cost'] for r in rows]),
             n_kp=np.array([r['n_kp'] for r in rows]), n_det=np.array([r['n_det'] for r in rows]), offsets=OFFSETS,
             tau_deg=np.rad2deg(TAU))
    print('wrote', out, len(rows))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cfg')
    ap.add_argument('--takes', nargs='*')
    ap.add_argument('--step', type=int, default=6, help='exo frames between samples (6 = ~4 Hz)')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    cfg = load_cfg(a.cfg)
    run(cfg, a.takes or cfg['takes'], a.step, a.out or cfg['P'](cfg['out_dir']) / 'cache' / 'geometry_frames.npz')
