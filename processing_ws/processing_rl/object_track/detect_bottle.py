"""Stage 0: rough 3D bottle centre per frame from teal colour blobs, triangulated across the exo cams.

Per frame and cam: teal blobs (bt_common.teal_mask). Every cross-cam blob pair is triangulated; a candidate is kept if
the rays meet (< 6 cm), it lies near the actors (< 1.5 m from a pelvis, 0 < z < 2.2 m) and is in front of all cams.
Blobs larger than 2.5x a bottle's projected area at that depth are rejected (clothes). Candidates gather support from
blobs in the other cams. Track runs shorter than 5 frames are dropped (spurious 2-view matches on clothes); frames
without a detection are interpolated / held constant by the tracker. A Viterbi pass over frames picks a temporally smooth track.
Output <out>/detect.npz: X (N,3) (nan = none), support (N,) cams agreeing, blobs[cam] (N,4) bbox x,y,w,h of the chosen
blob (or -1), crop[cam] (4,) a fixed per-cam crop (x0,y0,x1,y1) covering actors + bottle for SAM2.
Usage: python detect_bottle.py take_XX [--det colour|yolo]
--det yolo (2026-11-26, olive bottle of new_hand_over_test: near-black, no colour mask separates it from dark clothes):
blobs = YOLO-World 'bottle' boxes (conf >= 0.05) instead of colour components; the rest is unchanged.
"""
import sys, os, cv2, numpy as np
from bt_common import *

import argparse
_ap = argparse.ArgumentParser(); _ap.add_argument('take'); _ap.add_argument('--det', default='colour', choices=['colour', 'yolo'])
_ap.add_argument('--conf', type=float, default=0.05); _A = _ap.parse_args()
take = _A.take; out = f'{OUT}/{take}'
if _A.det == 'yolo':
    from ultralytics import YOLO
    _yw = YOLO(f'{WS}/multiagent-data-processing/processing/object_mesh/yolov8x-worldv2.pt'); _yw.set_classes(['bottle'])
    def _yolo_blobs(im):
        r = _yw.predict(im, conf=_A.conf, imgsz=1280, verbose=False)[0]
        out_ = []
        for (x0, y0, x1, y1), cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            w, h = x1 - x0, y1 - y0
            if w * h < 40: continue
            out_.append((np.array([(x0 + x1) / 2, (y0 + y1) / 2]), np.array([x0, y0, w, h, 0.8 * w * h, 1000 * cf])))
        return out_; os.makedirs(out, exist_ok=True)
cams = load_calib(CALIB); E = np.load(f'{EXPORT}/{take}.npz'); J = E['joints']; N = J.shape[1]
pel = J[:, :, 0]                                   # (2,N,3)
caps = {c: cv2.VideoCapture(f'{UND}/{take}/{c}.mp4') for c in CAMS}
blobs = {c: [] for c in CAMS}
for f in range(N):
    for c in CAMS:
        ok, im = caps[c].read(); assert ok, (c, f)
        if _A.det == 'yolo': bl = _yolo_blobs(im)
        else:
            m = teal_mask(im).astype(np.uint8)
            n, lab, st, cen = cv2.connectedComponentsWithStats(m)
            bl = [(cen[k], st[k]) for k in range(1, n) if 40 <= st[k, 4] <= 30000]
        blobs[c].append(bl)
print('blobs per cam (mean/frame):', {c: np.mean([len(b) for b in blobs[c]]).round(1) for c in CAMS})

cands = []   # per frame: list of (X, support, {cam: blob idx})
for f in range(N):
    cf = []
    for i, ci in enumerate(CAMS):
        for j, cj in enumerate(CAMS):
            if j <= i: continue
            for a, (ua, sa) in enumerate(blobs[ci][f]):
                for b, (ub, sb) in enumerate(blobs[cj][f]):
                    X, res = triangulate([ray(cams[ci], ua), ray(cams[cj], ub)])
                    if res > 0.06 or not (0.0 < X[2] < 2.2): continue
                    if np.linalg.norm(pel[:, f, :2] - X[:2], axis=1).min() > 1.5: continue
                    if any(project(cams[c], X)[1] < 0.3 for c in CAMS): continue
                    # blob size must fit a bottle (0.09 x 0.30 m) at this depth: big teal regions are clothes
                    aexp = {c: BLOB_AREA_M2 * cams[c]['K'][0, 0] ** 2 / project(cams[c], X)[1] ** 2 for c in CAMS}
                    if sa[4] > 2.5 * aexp[ci] or sb[4] > 2.5 * aexp[cj]: continue
                    sel = {ci: a, cj: b}; area = min(sa[4], aexp[ci]) + min(sb[4], aexp[cj])
                    for ck in CAMS:
                        if ck in sel: continue
                        u, _ = project(cams[ck], X)
                        for k, (uk, sk) in enumerate(blobs[ck][f]):
                            x, y, w, h = sk[:4]
                            if x - 15 <= u[0] <= x + w + 15 and y - 15 <= u[1] <= y + h + 15 and sk[4] <= 2.5 * aexp[ck]:
                                sel[ck] = k; area += min(sk[4], aexp[ck]); break
                    cf.append((X, len(sel), sel, area))
    cands.append(cf)
print('frames with >=1 candidate:', sum(len(c) > 0 for c in cands), '/', N)
# Viterbi: state = candidate or 'none'; cost = -support + motion penalty
INF = 1e9; NONE_COST = -1.0
costs = []; back = []
for f in range(N):
    nc = len(cands[f]); cur = np.zeros(nc + 1); bk = np.zeros(nc + 1, int)
    unary = np.r_[[-(c[1] + 0.3 * np.log1p(c[3])) for c in cands[f]], NONE_COST]
    if f == 0: cur = unary; bk[:] = -1
    else:
        prev = costs[-1]; pc = cands[f - 1]
        for k in range(nc + 1):
            best = (INF, -1)
            for p in range(len(pc) + 1):
                if k < nc and p < len(pc): d = np.linalg.norm(cands[f][k][0] - pc[p][0]); tr = 0 if d < 0.05 else (d - 0.05) * 40
                else: tr = 0.5
                v = prev[p] + tr
                if v < best[0]: best = (v, p)
            cur[k] = best[0] + unary[k]; bk[k] = best[1]
    costs.append(cur); back.append(bk)
k = int(np.argmin(costs[-1])); path = []
for f in range(N - 1, -1, -1):
    path.append(k); k = back[f][k] if f > 0 else k
path = path[::-1]
X = np.full((N, 3), np.nan); sup = np.zeros(N, int); bb = {c: -np.ones((N, 4), int) for c in CAMS}
for f, k in enumerate(path):
    if k < len(cands[f]):
        X[f], sup[f], sel = cands[f][k][0], cands[f][k][1], cands[f][k][2]
        for c, i in sel.items(): bb[c][f] = blobs[c][f][i][1][:4]
# drop short isolated runs and runs that jump > 0.3 m from their neighbours' interpolation
ok = ~np.isnan(X[:, 0]); f = 0
while f < N:
    if ok[f]:
        g = f
        while g < N and ok[g] and (g == f or np.linalg.norm(X[g] - X[g - 1]) < 0.15): g += 1
        if g - f < 5: X[f:g] = np.nan; sup[f:g] = 0; [bb[c].__setitem__(slice(f, g), -1) for c in CAMS]
        f = g
    else: f += 1
# crops: actors + bottle track, padded
crop = {}
for c in CAMS:
    pts = [project(cams[c], J[:, :, j].reshape(-1, 3))[0] for j in range(0, 55)]
    pts = np.concatenate(pts + [project(cams[c], X[~np.isnan(X[:, 0])])[0]])
    x0, y0 = np.percentile(pts, 0.5, 0) - 120; x1, y1 = np.percentile(pts, 99.5, 0) + 120
    crop[c] = np.array([max(0, x0), max(0, y0), min(IMG_W, x1), min(IMG_H, y1)]).astype(int)
print('frames with track:', (~np.isnan(X[:, 0])).sum(), 'support hist', np.bincount(sup, minlength=4).tolist())
print('crops', {c: crop[c].tolist() for c in CAMS})
ok = ~np.isnan(X[:, 0])
print('z range', np.nanmin(X[:, 2]).round(2), np.nanmax(X[:, 2]).round(2), 'xy start', X[ok][0].round(2), 'end', X[ok][-1].round(2))
np.savez(f'{out}/detect.npz', X=X, support=sup, **{f'blob_{c}': bb[c] for c in CAMS}, **{f'crop_{c}': crop[c] for c in CAMS})
