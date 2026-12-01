"""Cue 2 (cover gesture): while an ego camera is dark because its wearer holds a hand over the lens, which 3D person has
a hand at their head?

Cover intervals (exo frames) come from the take segmentation (takes.json covers_display_s, ego luma), for the cameras in
cfg['cover_cams'] (this session: C between takes, H at session start/end). SMPL-X only exists inside the takes, so the
check uses 2D YOLO-pose on the RAW exo frames (fisheye keypoints undistorted to the pinhole calib of the MaMMA yaml)
in the part of each cover that touches a processed take: the first `win` s after a take ends (cover starts within
`gap` frames of the take end) and the last `win` s before a take starts. Identity of each 2D person in each exo camera
= Hungarian match of its torso keypoints to the SMPL-X joints of the adjacent take's boundary frame projected into
that camera (people barely move in 1-2 s). Per body and frame: head = triangulated nose/eyes/ears, wrists triangulated
(>= 2 cams); d = min wrist-head distance (m). Score per (cover cam, body): fraction of frames with d < HAND_AT_HEAD and
the median d. Cost = median wrist-head distance in m (lower = better).

Output: <out>/cache/cover_frames.npz (per frame / body d) and cover_cost.json.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SMPLX_COCO, exo_project, exo_ray, load_cfg, load_exo_calib, load_take, triangulate

HAND_AT_HEAD = 0.35       # m, wrist-head(centre) distance that counts as "hand at head" (palm over a forehead camera)
KP_CONF = 0.4
TORSO = [5, 6, 11, 12]
MATCH_PX = 250.0


def cover_windows(cfg, win_s, gap):
    from exo_time import disp_to_exo
    T = json.load(open(cfg['P'](cfg['takes_json'])))
    ex = T['timing']['exo']; fps = T['exo_real_fps']
    takes = {t['name']: t for t in T['takes'] if t['name'] in cfg['takes']}
    W = []
    for cam in cfg['cover_cams']:
        for a, b in T['covers_display_s'][f'EgoCam_{cam}']:
            fa, fb = [int(round(float(x))) for x in disp_to_exo(ex, [a, b])]
            n = int(win_s * fps)
            for name, tk in takes.items():
                if 0 <= fa - tk['exo_end'] <= gap:     # cover starts right after this take
                    W.append(dict(cam=cam, cover=[fa, fb], take=name, anchor='end', frames=[fa, min(fb, fa + n)]))
                if 0 <= tk['exo_start'] - fb <= gap:   # cover ends right before this take
                    W.append(dict(cam=cam, cover=[fa, fb], take=name, anchor='start', frames=[max(fa, fb - n), fb]))
    return W


class RawExo:
    def __init__(self, cfg, cam):
        d = np.load(cfg['P'](cfg['exo_raw_dir']) / f'{cam}.npz')
        self.cap = cv2.VideoCapture(str(cfg['P'](cfg['exo_raw_dir']) / f'{cam}.mp4'))
        W, H = self.cap.get(3), self.cap.get(4)
        self.K = d['K'].copy(); self.K[0] *= W / d['image_size'][0]; self.K[1] *= H / d['image_size'][1]
        self.D = d['D'].reshape(4)

    def read(self, f):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, im = self.cap.read()
        return im if ok else None

    def undistort(self, uv):
        p = np.ascontiguousarray(uv.reshape(-1, 1, 2), dtype=np.float64)
        return cv2.fisheye.undistortPoints(p, self.K, self.D, P=self.K).reshape(uv.shape)


def detect(cfg, W, step):
    from ultralytics import YOLO
    model = YOLO(str(cfg['P'](cfg['pose_model'])))
    raws = {c: RawExo(cfg, c) for c in cfg['exo_cams']}
    out = []
    for w in W:
        for f in range(w['frames'][0], w['frames'][1], step):
            per = {}
            for c, R in raws.items():
                im = R.read(f)
                if im is None: continue
                r = model(im, verbose=False, conf=0.3)[0]
                if r.keypoints is None or len(r.boxes) == 0: per[c] = np.zeros((0, 17, 3)); continue
                kp = np.concatenate([r.keypoints.xy.cpu().numpy(), r.keypoints.conf.cpu().numpy()[..., None]], -1)
                kp[..., :2] = R.undistort(kp[..., :2])
                per[c] = kp
            out.append(dict(w=w, f=f, kp=per))
        print('window', w['cam'], w['take'], w['anchor'], w['frames'], flush=True)
    return out


def analyse(cfg, dets):
    cams = load_exo_calib(cfg['P'](cfg['exo_calib']))
    takes = {}
    rows = []
    for d in dets:
        w = d['w']
        if w['take'] not in takes: takes[w['take']] = load_take(cfg, w['take'])
        T = takes[w['take']]
        ti = len(T['exo']) - 1 if w['anchor'] == 'end' else 0
        X = T['J'][:, ti][:, SMPLX_COCO]                 # (B, 17, 3)
        B = X.shape[0]
        obs = {b: {} for b in range(B)}                  # body -> cam -> kp (17, 3)
        for c, kp in d['kp'].items():
            if len(kp) == 0: continue
            pr = exo_project(cams[c], X)                 # (B, 17, 2)
            cost = np.full((B, len(kp)), MATCH_PX)
            for b in range(B):
                for p in range(len(kp)):
                    m = (kp[p, TORSO, 2] > KP_CONF) & np.isfinite(pr[b, TORSO]).all(1)
                    if m.sum() >= 2:
                        cost[b, p] = np.median(np.linalg.norm(kp[p, TORSO][m, :2] - pr[b, TORSO][m], axis=1))
            bi, pi = linear_sum_assignment(cost)
            for b, p in zip(bi, pi):
                if cost[b, p] < MATCH_PX: obs[b][c] = kp[p]
        dist = np.full(B, np.nan); nc = np.zeros(B, int)
        for b in range(B):
            def tri(idx):
                O, Dd = [], []
                for c, kp in obs[b].items():
                    m = kp[idx, 2] > KP_CONF
                    if m.any():
                        O.append(cams[c]['C']); Dd.append(exo_ray(cams[c], kp[idx][m, :2].mean(0)))
                return triangulate(O, Dd) if len(O) >= 2 else None
            head = tri([0, 1, 2, 3, 4])
            wr = [tri([9]), tri([10])]
            nc[b] = len(obs[b])
            ds = [np.linalg.norm(x - head) for x in wr if x is not None and head is not None]
            if ds: dist[b] = min(ds)
        rows.append(dict(cam=w['cam'], take=w['take'], anchor=w['anchor'], f=d['f'], d=dist, ncam=nc))
    return rows


def costs(cfg, rows):
    B = len(rows[0]['d'])
    res = {}
    for cam in cfg['cover_cams']:
        R = [r for r in rows if r['cam'] == cam]
        if not R: continue
        D = np.array([r['d'] for r in R])
        frac = np.array([np.mean(D[np.isfinite(D[:, b]), b] < HAND_AT_HEAD) if np.isfinite(D[:, b]).any() else np.nan
                         for b in range(B)])
        med = np.array([np.nanmedian(D[:, b]) if np.isfinite(D[:, b]).any() else np.nan for b in range(B)])
        per_win = {}
        for r in R:
            k = f"{r['take']}_{r['anchor']}"
            per_win.setdefault(k, []).append(r['d'])
        res[cam] = dict(frac_hand_at_head=frac.tolist(), median_dist_m=med.tolist(), n_frames=len(R),
                        cost=med.tolist(),
                        per_window_frac={k: np.nanmean(np.array(v) < HAND_AT_HEAD, 0).round(2).tolist() for k, v in per_win.items()},
                        per_window_median_m={k: np.nanmedian(np.array(v), 0).round(2).tolist() for k, v in per_win.items()})
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cfg')
    ap.add_argument('--win', type=float, default=1.5, help='seconds of each cover next to a take')
    ap.add_argument('--gap', type=int, default=30, help='max exo frames between take edge and cover edge')
    ap.add_argument('--step', type=int, default=3)
    ap.add_argument('--redetect', action='store_true')
    a = ap.parse_args()
    cfg = load_cfg(a.cfg)
    outd = cfg['P'](cfg['out_dir']); (outd / 'cache').mkdir(parents=True, exist_ok=True)
    cache = outd / 'cache' / 'cover_dets.npy'
    W = cover_windows(cfg, a.win, a.gap)
    print(len(W), 'windows:', [(w['cam'], w['take'], w['anchor']) for w in W])
    if cache.exists() and not a.redetect:
        dets = list(np.load(cache, allow_pickle=True))
    else:
        dets = detect(cfg, W, a.step)
        np.save(cache, np.array(dets, dtype=object), allow_pickle=True)
    rows = analyse(cfg, dets)
    np.savez(outd / 'cache' / 'cover_frames.npz', cam=[r['cam'] for r in rows], take=[r['take'] for r in rows],
             anchor=[r['anchor'] for r in rows], f=[r['f'] for r in rows], d=np.array([r['d'] for r in rows]),
             ncam=np.array([r['ncam'] for r in rows]))
    res = costs(cfg, rows)
    json.dump(res, open(outd / 'cache' / 'cover_cost.json', 'w'), indent=1)
    print(json.dumps(res, indent=1))
