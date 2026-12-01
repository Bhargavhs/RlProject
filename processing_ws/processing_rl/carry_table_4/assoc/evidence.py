"""Evidence sheets per ego camera (run after assoc.py):
  evidence/geometry_EgoCam_X.jpg: rows = sample frames (spread over takes); columns = ego frame with the other bodies'
     3D skeletons projected under the CHOSEN wearer (rotation fitted as in cue_geometry), the same under the RUNNER-UP
     wearer (best other body for this camera), and the chosen body's exo crop at the same instant.
     White boxes/circles = YOLO detections used; coloured skeletons = body_0 red, body_1 blue, body_2 green, body_3 magenta
     (thin = the hypothesised wearer's own limbs).
  evidence/cover_EgoCam_X.jpg (cover cams): exo crops of every body during the camera's cover, with the wrist-head
     distance, next to the dark ego frame.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SMPLX_COCO, EgoPersons, ego_frame_map, exo_project, load_cfg, load_exo_calib, load_take
from render import BODY_COL, exo_crop, hyp_overlay, read_frame


def label(im, txt, scale=1.0):
    cv2.putText(im, txt, (8, int(30 * scale)), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5)
    cv2.putText(im, txt, (8, int(30 * scale)), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2)
    return im


def best_exo(cfg, cams, take, t, J_b):
    """exo camera where the body's projection is largest (and inside the image)."""
    best = (0, None)
    for cn in cfg['exo_cams']:
        uv = exo_project(cams[cn], J_b[:76]); uv = uv[np.isfinite(uv).all(1)]
        if len(uv) < 10: continue
        inside = ((uv[:, 0] > 0) & (uv[:, 0] < 1920) & (uv[:, 1] > 0) & (uv[:, 1] < 1080)).mean()
        h = (uv[:, 1].max() - uv[:, 1].min()) * inside
        if h > best[0]: best = (h, cn)
    return best[1]


def geometry_sheet(cfg, A, cam, n_rows, out):
    G = A['cues']['geometry']
    cams_l = A['cams']; ci = cams_l.index(cam)
    chosen = int(A['assignment'][f'EgoCam_{cam}'].split('_')[1])
    row = np.array(G['session']['cost'][ci]); row[chosen] = np.inf
    runner = int(np.argmin(row))
    offs = G['offsets_fwd_left_up_m'][cam]
    d = np.load(cfg['P'](cfg['out_dir']) / 'cache' / 'geometry_frames.npz')
    m = (d['cam'] == cam) & (d['n_det'] >= 2) & np.isin(d['take'], A['takes'])
    idx = np.where(m)[0]
    # spread over takes: per take the frame with the largest chosen-vs-runner difference + a random one
    picks = []
    rng = np.random.default_rng(1)
    for tk in A['takes']:
        ii = idx[d['take'][idx] == tk]
        if len(ii) == 0: continue
        picks.append(int(rng.choice(ii)))
    picks = picks[:n_rows]
    exo_cams = load_exo_calib(cfg['P'](cfg['exo_calib']))
    EP = EgoPersons(cfg, cam)
    rows = []
    for f in picks:
        tk, t, raw = str(d['take'][f]), int(d['t'][f]), int(d['ego'][f])
        T = load_take(cfg, tk)
        img = read_frame(cfg['P'](cfg['ego'][cam]['clip']), raw - EP.A)
        pe = EP.at_raw(raw)
        a, sa = hyp_overlay(img, EP, pe, T['J'][:, t], chosen, np.array(offs[f'body_{chosen}']), f'{cam} CHOSEN')
        b, sb = hyp_overlay(img, EP, pe, T['J'][:, t], runner, np.array(offs[f'body_{runner}']), f'{cam} runner-up')
        a = cv2.resize(a, (768, 432)); b = cv2.resize(b, (768, 432))
        cn = best_exo(cfg, exo_cams, tk, t, T['J'][chosen, t])
        ex = read_frame(cfg['P'](cfg['exo_undist_dir']) / tk / f'{cn}.mp4', t)
        cr = exo_crop(ex, exo_cams[cn], T['J'][chosen, t], size=(288, 432))
        cv2.rectangle(cr, (0, 0), (287, 431), BODY_COL[chosen], 6)
        label(cr, f'body_{chosen} {cn}', 0.8)
        cv2.putText(a, f'{tk} exo t={t}', (10, 420), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        rows.append(np.hstack([a, b, cr]))
    if rows:
        cv2.imwrite(str(out / f'geometry_EgoCam_{cam}.jpg'), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return chosen, runner


def cover_sheet(cfg, A, cam, out, n_rows=4):
    from cue_cover import RawExo
    p = cfg['P'](cfg['out_dir']) / 'cache' / 'cover_frames.npz'
    if not p.exists(): return
    d = np.load(p)
    m = np.where(d['cam'] == cam)[0]
    if len(m) == 0: return
    chosen = int(A['cues']['cover']['assignment'][cam].split('_')[1])
    exo_cams = load_exo_calib(cfg['P'](cfg['exo_calib']))
    # one frame per window (take, anchor): the middle sample
    keys = []
    for i in m:
        k = (str(d['take'][i]), str(d['anchor'][i]))
        if k not in [x[0] for x in keys]: keys.append((k, [j for j in m if (str(d['take'][j]), str(d['anchor'][j])) == k]))
    sel = [ks[len(ks) // 2] for _, ks in keys]
    sel = [sel[i] for i in np.linspace(0, len(sel) - 1, min(n_rows, len(sel))).astype(int)]
    raws = {}
    rows = []
    from exo_time import exo_to_disp
    TM = json.load(open(cfg['P'](cfg['timing'])))
    for i in sel:
        tk, anc, f = str(d['take'][i]), str(d['anchor'][i]), int(d['f'][i])
        T = load_take(cfg, tk)
        ti = len(T['exo']) - 1 if anc == 'end' else 0
        tiles = []
        # dark ego frame at the same instant (raw ego video)
        disp = float(exo_to_disp(TM['exo'], f))
        ef = int(round((disp - TM[f'EgoCam_{cam}']['offset']) * TM[f'EgoCam_{cam}']['fps']))
        eg = read_frame(cfg['P'](cfg['ego'][cam]['raw']), ef)
        eg = cv2.resize(eg, (320, 180)) if eg is not None else np.zeros((180, 320, 3), np.uint8)
        eg = np.vstack([eg, np.zeros((180, 320, 3), np.uint8)])
        label(eg, f'EgoCam_{cam} luma {eg[:180].mean():.0f}', 0.6)
        cv2.putText(eg, f'{tk} {anc}: exo {f}', (8, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        tiles.append(eg)
        for b in range(T['J'].shape[0]):
            cn = best_exo(cfg, exo_cams, tk, ti, T['J'][b, ti])
            if cn not in raws: raws[cn] = RawExo(cfg, cn)
            R = raws[cn]
            im = R.read(f)
            mp = cv2.fisheye.initUndistortRectifyMap(R.K, R.D, np.eye(3), R.K, (1920, 1080), cv2.CV_16SC2)
            im = cv2.remap(im, mp[0], mp[1], cv2.INTER_LINEAR)
            cr = exo_crop(im, exo_cams[cn], T['J'][b, ti], pad=0.3, size=(240, 360))
            cv2.rectangle(cr, (0, 0), (239, 359), BODY_COL[b], 8 if b == chosen else 3)
            dist = d['d'][i, b]
            label(cr, f'body_{b} {cn}', 0.6)
            cv2.putText(cr, f'wrist-head {dist:.2f} m' if np.isfinite(dist) else 'n/a', (8, 350),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            tiles.append(cr)
        rows.append(np.hstack(tiles))
    cv2.imwrite(str(out / f'cover_EgoCam_{cam}.jpg'), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cfg')
    ap.add_argument('--rows', type=int, default=5)
    a = ap.parse_args()
    cfg = load_cfg(a.cfg)
    outd = cfg['P'](cfg['out_dir'])
    A = json.load(open(outd / 'assignment.json'))
    ev = outd / 'evidence'; ev.mkdir(exist_ok=True)
    for cam in A['cams']:
        c, r = geometry_sheet(cfg, A, cam, a.rows, ev)
        print(cam, 'chosen body', c, 'runner-up', r)
        if 'cover' in A['cues'] and cam in A['cues']['cover']['rows']:
            cover_sheet(cfg, A, cam, ev)
    app = outd / 'cache' / 'appearance_crops.jpg'
    if app.exists():
        import shutil; shutil.copy(app, ev / 'appearance_crops.jpg')
