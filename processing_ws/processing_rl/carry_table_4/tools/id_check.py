"""Per-camera identity check of a MaMMA take with N people (2026-11-28).

For every camera, frame, 2D slot s and fitted 3D body b: median px distance between the ma_2d landmarks of slot s and
the 512 landmarks of body b (verts_512 @ pred_vertices) projected into the camera. Slot s should match body s:
  - swap:  for slot s another body is clearly closer than body s (by --margin px)
  - bad:   err[s, s] > --bad_px (wrong person / front-back flipped body / poor fit)
Prints run-length summaries, writes <out>.json, and (with --sheet) a contact sheet with each body's projected landmarks
drawn in its own colour + label (and the 2D slot's centroid as a ring with the slot number) for eye checks.

  python id_check.py take_29 [--ds rl_carry_table_4_agent_test] [--tag rl] [--out work/idcheck/take_29_rl] [--sheet 8]
"""
import os as _rlp_os  # portable paths: see paths.env.example
_RLP_ROOT = _rlp_os.environ.get('RLP_ROOT') or _rlp_os.path.normpath(_rlp_os.path.join(_rlp_os.path.dirname(_rlp_os.path.abspath(__file__)), '../../../..'))
import argparse, json, os, pickle, sys
import cv2, numpy as np
sys.path.insert(0, f'{_RLP_ROOT}/processing_ws/processing/id_repair')
from repair_mask_ids import load_calib  # noqa: E402

M = f'{_RLP_ROOT}/mamma'
ap = argparse.ArgumentParser()
ap.add_argument('take'); ap.add_argument('--ds', default='rl_carry_table_4_agent_test'); ap.add_argument('--tag', default='rl')
ap.add_argument('--out', required=True); ap.add_argument('--sheet', type=int, default=0, help='frames in the sheet')
ap.add_argument('--frames', default=None, help='explicit comma-separated frames for the sheet')
ap.add_argument('--margin', type=float, default=15.0); ap.add_argument('--bad_px', type=float, default=40.0)
ap.add_argument('--width', type=int, default=640)
a = ap.parse_args()
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
cams = load_calib(f'{M}/configs/examples/calib/{a.ds}.yaml')
d2, d3 = f'{M}/output/ma_2d/{a.tag}/{a.ds}/{a.take}', f'{M}/output/ma_3d/{a.tag}/{a.ds}/{a.take}'
cam_names = sorted(f[:-4] for f in os.listdir(d2) if f.startswith('cam_') and f.endswith('.npz'))
D = {c: np.load(f'{d2}/{c}.npz') for c in cam_names}
T, B = D[cam_names[0]]['landmarks'].shape[:2]
W = pickle.load(open(f'{M}/data/body_models/downsampled_verts/verts_512.pkl', 'rb'))
W = W.numpy() if hasattr(W, 'numpy') else np.asarray(W)
LM3 = np.stack([np.einsum('kv,tvd->tkd', W, np.load(f'{d3}/verts_joints_body_id-{b:02d}.npz')['pred_vertices'])
                for b in range(B)])                                     # (B, T, 512, 3)


def project(c, X):
    Xc = (X - cams[c]['C']) @ cams[c]['R']; u = Xc @ cams[c]['K'].T
    return u[..., :2] / u[..., 2:3]


P = {c: project(c, LM3) for c in cam_names}                             # (B, T, 512, 2)
rep, ERR = {}, {}
for c in cam_names:
    L, V = D[c]['landmarks'][..., :2], D[c]['visibilities'] > 0.5
    err = np.full((T, B, B), np.nan)                                   # [t, slot, body]
    for t in range(T):
        for s in range(B):
            m = V[t, s]
            if m.sum() < 20: continue
            for b in range(B):
                err[t, s, b] = np.median(np.linalg.norm(L[t, s, m] - P[c][b, t, m], axis=-1))
    ERR[c] = err
    diag = np.stack([err[:, s, s] for s in range(B)], 1)
    other = np.stack([np.nanmin(np.where(np.eye(B, dtype=bool)[s], np.inf, err[:, s]), axis=1) for s in range(B)], 1)
    swap = (other + a.margin < diag)
    bad = diag > a.bad_px
    r = dict(diag_px_median=np.round(np.nanmedian(diag, 0), 1).tolist(),
             diag_px_p95=np.round(np.nanpercentile(diag, 95, 0), 1).tolist(),
             slot_visible_frames=(~np.isnan(diag)).sum(0).tolist(), swap_frames=swap.sum(0).tolist(),
             bad_frames=bad.sum(0).tolist())
    runs = {}
    for s in range(B):
        for name, mask in (('swap', swap[:, s]), ('bad', bad[:, s])):
            rr = []
            for t in np.flatnonzero(mask):
                if rr and t <= rr[-1][1] + 3: rr[-1][1] = int(t)
                else: rr.append([int(t), int(t)])
            if rr:
                closest = [int(np.nanargmin(err[(x + y) // 2, s])) if not np.isnan(err[(x + y) // 2, s]).all() else -1 for x, y in rr]
                runs[f'slot{s}_{name}'] = [[x, y, cl] for (x, y), cl in zip(rr, closest)]
    r['runs [start, end, closest body at mid]'] = runs
    rep[c] = r
    print(c, json.dumps(r))
json.dump(rep, open(f'{a.out}.json', 'w'), indent=1)
np.savez(f'{a.out}_err.npz', **ERR)

if a.sheet or a.frames:
    COL = [(0, 0, 255), (0, 200, 0), (255, 80, 0), (0, 220, 255), (255, 0, 255), (255, 255, 0)]
    fr = [int(x) for x in a.frames.split(',')] if a.frames else np.linspace(0, T - 1, a.sheet).round().astype(int).tolist()
    rows = []
    for c in cam_names:
        cap = cv2.VideoCapture(f'{M}/data/{a.ds}/{a.take}/videos/{c}.mp4'); imgs = {}; f = 0
        while f <= max(fr):
            ok, im = cap.read()
            if not ok: break
            if f in fr: imgs[f] = im
            f += 1
        row = []
        for t in fr:
            im = imgs.get(t, np.zeros((1080, 1920, 3), np.uint8)).copy()
            for b in range(B):
                for u, v in P[c][b, t, ::4]:
                    if 0 <= u < 1920 and 0 <= v < 1080: cv2.circle(im, (int(u), int(v)), 3, COL[b], -1)
                top = P[c][b, t][np.argmin(P[c][b, t, :, 1])]
                cv2.putText(im, f'B{b}', (int(top[0]) - 20, int(top[1]) - 15), cv2.FONT_HERSHEY_SIMPLEX, 1.6, COL[b], 4)
            V = D[c]['visibilities'][t] > 0.5
            for s in range(B):
                if V[s].sum() < 20: continue
                u, v = np.median(D[c]['landmarks'][t, s, V[s], :2], 0)
                cv2.circle(im, (int(u), int(v)), 26, COL[s], 4)
                cv2.putText(im, str(s), (int(u) - 10, int(v) + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, COL[s], 3)
            cv2.putText(im, f'{c} f{t}', (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 5)
            row.append(cv2.resize(im, (a.width, a.width * 9 // 16)))
        rows.append(np.concatenate(row, 1))
    sheet = np.concatenate(rows, 0)
    cv2.imwrite(f'{a.out}_sheet.jpg', sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print('sheet', f'{a.out}_sheet.jpg', sheet.shape)
