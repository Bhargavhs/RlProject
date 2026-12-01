"""Drawing helpers: ego frame with detections and the bodies projected under a hypothesis; exo crops."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import COCO_EDGES, HEAD, SMPLX_COCO, exo_project, torso_frame
from cue_geometry import detections, score_frame

BODY_COL = [(60, 60, 230), (230, 160, 40), (60, 200, 60), (200, 60, 200)]   # BGR body_0..3


def read_frame(path, idx, _cache={}):
    cap = _cache.get(str(path))
    if cap is None:
        cap = _cache[str(path)] = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    ok, im = cap.read()
    return im if ok else None


def draw_dets(im, dets):
    for ix, uv, box in dets:
        cv2.rectangle(im, tuple(int(v) for v in box[:2]), tuple(int(v) for v in box[2:4]), (255, 255, 255), 2)
        for u, v in uv:
            cv2.circle(im, (int(u), int(v)), 9, (255, 255, 255), 2)


def draw_hyp(im, cal, X, c, R, match, wearer, label):
    """X (B, 17, 3) world joints, c centre, R world->camera rotation; match {det: body}."""
    B = X.shape[0]
    for b in range(B):
        D = (X[b] - c) @ R.T
        uv = cal.project(D)
        dist = np.linalg.norm(X[b] - c, axis=-1)
        col = BODY_COL[b]
        th = 4 if b != wearer else 2
        for i, j in COCO_EDGES:
            if dist[i] < 0.35 or dist[j] < 0.35: continue
            if np.isfinite(uv[[i, j]]).all() and np.abs(uv[[i, j]]).max() < 4000:
                cv2.line(im, tuple(uv[i].astype(int)), tuple(uv[j].astype(int)), col, th)
        for j in range(17):
            if dist[j] >= 0.35 and np.isfinite(uv[j]).all() and np.abs(uv[j]).max() < 4000:
                cv2.circle(im, tuple(uv[j].astype(int)), 6, col, -1)
        # label at the projected neck/shoulder midpoint
        m = np.nanmean(uv[[5, 6]], 0)
        if np.isfinite(m).all() and np.abs(m).max() < 4000 and b != wearer:
            cv2.putText(im, f'body_{b}', tuple(np.clip(m.astype(int), 10, [im.shape[1] - 150, im.shape[0] - 10])),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4, col, 4)
    cv2.putText(im, label, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 0, 0), 9)
    cv2.putText(im, label, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 3)


def hyp_overlay(img, EP, pe, J_t, hyp, d, label=''):
    """img: ego frame (upright); pe: (kp, box) persons; J_t (B, 127, 3); hyp: wearer body; d offset [fwd, left, up]."""
    X = J_t[:, SMPLX_COCO]
    c = J_t[hyp, HEAD] + torso_frame(J_t[hyp]) @ d
    dets = detections(*pe)
    im = img.copy()
    draw_dets(im, dets)
    if dets:
        rays = [EP.cal.unproject(uv) for _, uv, _ in dets]
        s, det = score_frame(rays, [ix for ix, _, _ in dets], X, np.ones(X.shape[:2], bool), c, EP.cal, hyp)
        if det is not None:
            draw_hyp(im, EP.cal, X, c, det[0], det[1], hyp, f'{label} wearer=body_{hyp} cost={s:.2f}')
            return im, s
    cv2.putText(im, f'{label} wearer=body_{hyp} (no detections)', (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 3)
    return im, np.nan


def exo_crop(img, cam, J_body, pad=0.15, size=(240, 360)):
    """Crop around one body's projected joints in an undistorted exo frame."""
    uv = exo_project(cam, J_body[:76])
    uv = uv[np.isfinite(uv).all(1)]
    if len(uv) < 5: return np.zeros((size[1], size[0], 3), np.uint8)
    x0, y0 = uv.min(0); x1, y1 = uv.max(0)
    w, h = x1 - x0, y1 - y0
    x0, x1 = x0 - pad * w, x1 + pad * w; y0, y1 = y0 - pad * h, y1 + pad * h
    H, W = img.shape[:2]
    x0, y0 = int(max(0, x0)), int(max(0, y0)); x1, y1 = int(min(W, x1)), int(min(H, y1))
    if x1 - x0 < 10 or y1 - y0 < 10: return np.zeros((size[1], size[0], 3), np.uint8)
    cr = img[y0:y1, x0:x1]
    s = min(size[0] / cr.shape[1], size[1] / cr.shape[0])
    cr = cv2.resize(cr, (max(1, int(cr.shape[1] * s)), max(1, int(cr.shape[0] * s))))
    out = np.zeros((size[1], size[0], 3), np.uint8)
    out[:cr.shape[0], :cr.shape[1]] = cr
    return out
