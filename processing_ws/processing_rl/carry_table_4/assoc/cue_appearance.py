"""Cue 3 (self-appearance): the wearer's own torso/clothes fill the bottom-centre of their (upright) ego image.
Compare that region with each 3D person's upper torso seen in the exo cameras.

Ego ROI: rows [ROI_Y0*H, H] (the torso right under the camera), cols [ROI_X0*W, ROI_X1*W] of the upright ego frame (R: the rotated clip), dark frames
(lens covered, mean luma < 30) skipped. Exo crop per body: box of the projected shoulders and the shoulder->hip midpoint
(upper torso, above the table edge), shrunk 15 % on each side, in every exo camera where it is >= 30 px wide and overlaps
no other body's torso box that is nearer (or within 0.3 m). Both images are gray-world balanced per frame first
(exo = backlit, ego GoPro auto exposure).
Features: (0, primary) relative colour: per crop median Lab, each feature z-scored over the items of
its own domain (the 4 ego ROIs / the 4 exo bodies), cost = Euclidean distance -> matches "darkest to darkest, bluest to
bluest" and cancels the global colour/exposure shift between the GoPros and the backlit exo cams; (a) HSV colour histogram (12 H x 4 S x 4 V), Hellinger distance between the pooled histograms;
(b) CLIP ViT-B/32 (open_clip, laion2b, offline cache) image embedding, 1 - cosine of the mean embeddings.
Output: cache/appearance_cost.json with both matrices (cams x bodies) and crops for the evidence sheet.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SMPLX_COCO, ego_frame_map, exo_project, load_cfg, load_exo_calib, load_take
from render import read_frame

ROI_Y0, ROI_X0, ROI_X1 = 0.9, 0.4, 0.6


def grayworld(im):
    """per-frame gray-world white balance + exposure: channel means of the whole frame -> 110."""
    m = im.reshape(-1, 3).astype(np.float32).mean(0)
    return np.clip(im.astype(np.float32) * (110.0 / np.maximum(m, 1)), 0, 255).astype(np.uint8)


def hsv_hist(img, mask=None):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], mask, [12, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
    return h / max(h.sum(), 1)


def lab_feat(img):
    """[median L, a, b] of a crop (Lab, 0-255 OpenCV scale)."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    return np.median(lab, 0)


def zscore_rows(F):
    """standardise each feature over the items of ONE domain (cancels the exo<->ego colour/exposure shift)."""
    return (F - F.mean(0)) / np.maximum(F.std(0), 1e-6)


def hellinger(p, q):
    return float(np.sqrt(max(0.0, 1 - np.sum(np.sqrt(p * q)))))


def torso_box(uv):
    """uv (17, 2) projected COCO joints -> upper torso box (x0, y0, x1, y1) or None."""
    s = uv[[5, 6]]; hmid = uv[[11, 12]].mean(0)
    pts = np.vstack([s, (s + hmid) / 2])
    if not np.isfinite(pts).all(): return None
    x0, y0 = pts.min(0); x1, y1 = pts.max(0)
    w, h = x1 - x0, y1 - y0
    return np.array([x0 + 0.15 * w, y0 + 0.1 * h, x1 - 0.15 * w, y1])


def run(cfg, per_take, use_clip):
    cams = load_exo_calib(cfg['P'](cfg['exo_calib']))
    ego_h = {c: [] for c in cfg['ego']}; ego_crops = {c: [] for c in cfg['ego']}
    B = None; body_h = None; body_crops = None
    for take in cfg['takes']:
        T = load_take(cfg, take)
        B, N = T['J'].shape[:2]
        if body_h is None: body_h = [[] for _ in range(B)]; body_crops = [[] for _ in range(B)]
        for t in np.linspace(N * 0.1, N * 0.9, per_take).astype(int):
            X = T['J'][:, t][:, SMPLX_COCO]
            for cn in cfg['exo_cams']:
                im = read_frame(cfg['P'](cfg['exo_undist_dir']) / take / f'{cn}.mp4', t)
                if im is None: continue
                im = grayworld(im)
                uv = exo_project(cams[cn], X)
                depth = np.linalg.norm(X[:, 5] - cams[cn]['C'], axis=1)
                boxes = [torso_box(uv[b]) for b in range(B)]
                for b in range(B):
                    bx = boxes[b]
                    if bx is None or bx[2] - bx[0] < 30 or bx[3] - bx[1] < 30: continue
                    cx, cy = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
                    occl = any(boxes[o] is not None and depth[o] < depth[b] + 0.3 and
                               boxes[o][0] - 30 < bx[2] and bx[0] < boxes[o][2] + 30 and
                               boxes[o][1] - 30 < bx[3] and bx[1] < boxes[o][3] + 30
                               for o in range(B) if o != b)   # any overlap with a nearer (or similar-depth) body
                    if occl: continue
                    x0, y0, x1, y1 = [int(v) for v in np.clip(bx, 0, [1919, 1079, 1919, 1079])]
                    if x1 - x0 < 20 or y1 - y0 < 20: continue
                    cr = im[y0:y1, x0:x1]
                    body_h[b].append(hsv_hist(cr)); body_crops[b].append(cr)
            for cam in cfg['ego']:
                h = ego_frame_map(cfg, take, cam)
                k = np.searchsorted(h['exo_frames'], T['exo'][t])
                if k >= len(h['exo_frames']): continue
                raw = int(h['ego_frames'][k])
                im = read_frame(cfg['P'](cfg['ego'][cam]['clip']), raw - cfg['ego'][cam]['clip_start'])
                if im is None or im.mean() < 30: continue
                im = grayworld(im)
                H, W = im.shape[:2]
                cr = im[int(ROI_Y0 * H):, int(ROI_X0 * W):int(ROI_X1 * W)]
                ego_h[cam].append(hsv_hist(cr)); ego_crops[cam].append(cr)
        print(take, 'done', flush=True)
    camsl = list(cfg['ego'])
    Eh = {c: np.mean(ego_h[c], 0) for c in camsl}
    Bh = [np.mean(body_h[b], 0) for b in range(B)]
    Mh = np.array([[hellinger(Eh[c], Bh[b]) for b in range(B)] for c in camsl])
    Fe = zscore_rows(np.array([np.median([lab_feat(x) for x in ego_crops[c]], 0) for c in camsl]))
    Fb = zscore_rows(np.array([np.median([lab_feat(x) for x in body_crops[b]], 0) for b in range(B)]))
    Mz = np.linalg.norm(Fe[:, None] - Fb[None], axis=-1)
    res = dict(cams=camsl, lab_z_dist=Mz.round(4).tolist(), lab_feat_note='[L, a, b] medians, z-scored within domain',
               ego_lab=np.array([np.median([lab_feat(x) for x in ego_crops[c]], 0) for c in camsl]).round(1).tolist(),
               body_lab=np.array([np.median([lab_feat(x) for x in body_crops[b]], 0) for b in range(B)]).round(1).tolist(),
               hist_hellinger=Mh.round(4).tolist(), n_ego=[len(ego_h[c]) for c in camsl],
               n_body=[len(body_h[b]) for b in range(B)], roi=[ROI_Y0, ROI_X0, ROI_X1])
    if use_clip:
        import open_clip
        import torch
        from PIL import Image
        model, _, prep = open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')
        model.eval()

        def emb(crops):
            with torch.no_grad():
                x = torch.stack([prep(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))) for c in crops])
                e = model.encode_image(x).float()
            e = e / e.norm(dim=-1, keepdim=True)
            m = e.mean(0)
            return (m / m.norm()).numpy()
        Ee = {c: emb(ego_crops[c]) for c in camsl}
        Be = [emb(body_crops[b]) for b in range(B)]
        Mc = np.array([[1 - float(Ee[c] @ Be[b]) for b in range(B)] for c in camsl])
        res['clip_1mcos'] = Mc.round(4).tolist()
    # small crop mosaics for the evidence sheet
    out = cfg['P'](cfg['out_dir']) / 'cache'
    def mosaic(crops, n=6, size=(160, 120)):
        idx = np.linspace(0, len(crops) - 1, min(n, len(crops))).astype(int)
        return np.hstack([cv2.resize(crops[i], size) for i in idx]) if len(crops) else np.zeros((size[1], size[0], 3), np.uint8)
    rows = [mosaic(ego_crops[c]) for c in camsl] + [mosaic(body_crops[b]) for b in range(B)]
    w = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0))) for r in rows]
    labels = [f'ego {c} ROI' for c in camsl] + [f'body_{b} exo torso' for b in range(B)]
    for r, l in zip(rows, labels):
        cv2.putText(r, l, (5, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5)
        cv2.putText(r, l, (5, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.imwrite(str(out / 'appearance_crops.jpg'), np.vstack(rows))
    json.dump(res, open(out / 'appearance_cost.json', 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cfg')
    ap.add_argument('--per_take', type=int, default=8)
    ap.add_argument('--no_clip', action='store_true')
    a = ap.parse_args()
    run(load_cfg(a.cfg), a.per_take, not a.no_clip)
