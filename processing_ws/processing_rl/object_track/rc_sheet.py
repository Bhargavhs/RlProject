"""Overlay contact sheet: robot hull outline (green) + palms (C orange, H blue) on 3 cams at a few frames."""
import sys, os, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rc_common import *
take, name = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else 'track_raw.npz')
T = np.load(f'{OUT}/{take}/{name}')['T_world_obj']; cams = load_calib(CALIB); J, dz, _ = load_take(take); P = palms(J); N = len(T)
fr = np.linspace(0, N - 1, 7).astype(int)[1:-1]; rows = []
for f in fr:
    ims = []
    for c in CAMS:
        v = cv2.VideoCapture(f'{UND}/{take}/{c}.mp4'); v.set(1, f); _, im = v.read()
        m = render(cams[c], T[f]); cnt, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(im, cnt, -1, (0, 255, 0), 2)
        for a, col in ((0, (30, 120, 230)), (1, (230, 120, 40))):
            for h in range(2):
                u, _ = project(cams[c], P[a, h, f]); cv2.circle(im, tuple(int(x) for x in u), 7, col, -1)
        ys, xs = np.nonzero(m); cy, cx = (int(ys.mean()), int(xs.mean())) if len(ys) else (540, 960)
        y0, x0 = np.clip(cy - 200, 0, IMG_H - 400), np.clip(cx - 200, 0, IMG_W - 400)
        t = im[y0:y0 + 400, x0:x0 + 400].copy(); cv2.putText(t, f'{c} f{f}', (8, 24), 0, 0.7, (255, 255, 255), 2); ims.append(t)
    rows.append(np.hstack(ims))
p = f'/tmp/claude-1005/-home-bhargav-MS-RlProject/c3c4bd46-6e4f-49d9-9ff4-2b31776c2b96/scratchpad/robot/{take}_{name[:-4]}.jpg'
cv2.imwrite(p, cv2.resize(np.vstack(rows), None, fx=0.6, fy=0.6)); print(p)
