"""Debug contact sheet: crops around the detected / tracked bottle in every cam for sampled frames.
Usage: python sheet.py take_XX out.jpg [traj npz key-file] [step]"""
import sys, cv2, numpy as np
from bt_common import *
take, outp = sys.argv[1], sys.argv[2]; step = int(sys.argv[4]) if len(sys.argv) > 4 else 15
cams = load_calib(CALIB); D = np.load(f'{OUT}/{take}/detect.npz'); X = D['X']
T = np.load(sys.argv[3])['T_world_obj'] if len(sys.argv) > 3 and sys.argv[3] != '-' else None
P = silhouette_points(); N = len(X)
caps = {c: cv2.VideoCapture(f'{UND}/{take}/{c}.mp4') for c in CAMS}
rows = []
for f in range(N):
    ims = {c: caps[c].read()[1] for c in CAMS}
    if f % step: continue
    row = []
    for c in CAMS:
        im = ims[c].copy(); cx, cy = (IMG_W // 2, IMG_H // 2)
        if not np.isnan(X[f, 0]):
            u, _ = project(cams[c], X[f]); cx, cy = int(u[0]), int(u[1]); cv2.circle(im, (cx, cy), 4, (0, 0, 255), -1)
        b = D[f'blob_{c}'][f]
        if b[0] >= 0: cv2.rectangle(im, (b[0], b[1]), (b[0] + b[2], b[1] + b[3]), (0, 255, 0), 1)
        if T is not None:
            u, _ = project(cams[c], P @ T[f, :3, :3].T + T[f, :3, 3])
            cv2.polylines(im, [cv2.convexHull(u.astype(np.float32)).astype(np.int32)], True, (255, 0, 255), 1)
            cx, cy = map(int, project(cams[c], T[f, :3, 3])[0])
        cx = int(np.clip(cx, 150, IMG_W - 150)); cy = int(np.clip(cy, 150, IMG_H - 150))
        cr = cv2.resize(im[cy - 150:cy + 150, cx - 150:cx + 150], (240, 240))
        cv2.putText(cr, f'{c} f{f}', (4, 14), 0, 0.45, (255, 255, 255), 1); row.append(cr)
    rows.append(np.hstack(row))
# arrange rows in 2 columns
if len(rows) % 2: rows.append(np.zeros_like(rows[0]))
half = len(rows) // 2
cv2.imwrite(outp, np.hstack([np.vstack(rows[:half]), np.vstack(rows[half:])]))
