"""Identity-over-time sheet straight from an ID-repaired ma_masks take dir: rows = time windows, cols = mask id
(track); each cell = largest mask of that id in the window, per camera (background dimmed).
  python track_crops.py <masks take dir> <videos dir> <out.jpg> [--n 6] [--n_people 4]"""
import argparse, glob, os, re
import cv2, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('mdir'); ap.add_argument('vdir'); ap.add_argument('out')
ap.add_argument('--n', type=int, default=6); ap.add_argument('--n_people', type=int, default=4); ap.add_argument('--h', type=int, default=150)
a = ap.parse_args(); CN = ['cam_1', 'cam_2', 'cam_3']
files = {c: glob.glob(f'{a.mdir}/{c}/masks/*.png') for c in CN}
T = 1 + max(int(re.search(r'mask_(\d+)_', os.path.basename(p)).group(1)) for p in files['cam_1'])
edges = np.linspace(0, T, a.n + 1).astype(int); need = {}
pick = {}
for c in CN:
    for w in range(a.n):
        for k in range(1, a.n_people + 1):
            fs = [p for p in files[c] if p.endswith(f'_{k:02d}.png') and edges[w] <= int(re.search(r'mask_(\d+)_', os.path.basename(p)).group(1)) < edges[w + 1]]
            if fs:
                p = max(fs, key=os.path.getsize); pick[(c, w, k)] = p
                need.setdefault(c, set()).add(int(re.search(r'mask_(\d+)_', os.path.basename(p)).group(1)))
frames = {}
for c in CN:
    cap = cv2.VideoCapture(f'{a.vdir}/{c}.mp4'); f = 0
    while f <= max(need.get(c, {0})):
        ok, im = cap.read()
        if not ok: break
        if f in need.get(c, ()): frames[(c, f)] = im
        f += 1
W = int(a.h * 0.6); rows = []
for w in range(a.n):
    cells = []
    for k in range(1, a.n_people + 1):
        crops = []
        for c in CN:
            p = pick.get((c, w, k))
            if p is None: crops.append(np.zeros((a.h, W, 3), np.uint8)); continue
            f = int(re.search(r'mask_(\d+)_', os.path.basename(p)).group(1)); m = cv2.imread(p, 0) > 0
            im = frames[(c, f)].copy(); im[~m] //= 4; ys, xs = np.nonzero(m)
            cr = cv2.resize(im[ys.min():ys.max() + 1, xs.min():xs.max() + 1], (W, a.h))
            cv2.putText(cr, f'{c[-1]}:{f}', (2, a.h - 5), 0, 0.45, (0, 255, 0), 1); crops.append(cr)
        cell = np.concatenate(crops, 1); cv2.putText(cell, f'id{k} [{edges[w]},{edges[w+1]})', (3, 15), 0, 0.5, (0, 255, 255), 2)
        cells.append(np.pad(cell, ((0, 4), (0, 8), (0, 0))))
    rows.append(np.concatenate(cells, 1))
cv2.imwrite(a.out, np.concatenate(rows, 0)); print(a.out)
