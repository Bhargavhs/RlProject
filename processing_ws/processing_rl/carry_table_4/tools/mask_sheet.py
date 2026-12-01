"""Sheet of mask PNGs (per ID colour + label) over the take videos. rows = cams, cols = frames.
  python mask_sheet.py <ma_masks take dir> <videos dir> <out.jpg> --frames 0,60,120"""
import argparse, glob, os, re
import cv2, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('mdir'); ap.add_argument('vdir'); ap.add_argument('out')
ap.add_argument('--frames', required=True); ap.add_argument('--width', type=int, default=560)
a = ap.parse_args(); fr = [int(x) for x in a.frames.split(',')]
COL = [(0, 0, 255), (0, 200, 0), (255, 80, 0), (0, 220, 255), (255, 0, 255), (255, 255, 0), (128, 128, 255), (255, 255, 255)]
rows = []
for c in sorted(d for d in os.listdir(a.mdir) if d.startswith('cam_')):
    cap = cv2.VideoCapture(f'{a.vdir}/{c}.mp4'); imgs = {}; f = 0
    while f <= max(fr):
        ok, im = cap.read()
        if not ok: break
        if f in fr: imgs[f] = im
        f += 1
    row = []
    for t in fr:
        im = imgs.get(t, np.zeros((1080, 1920, 3), np.uint8)).astype(np.float32)
        lab = []
        for p in sorted(glob.glob(f'{a.mdir}/{c}/masks/mask_{t:04d}_*.png')):
            i = int(re.search(r'_(\d+)\.png$', p).group(1)); m = cv2.imread(p, 0) > 0
            if not m.any(): continue
            im[m] = 0.5 * im[m] + 0.5 * np.array(COL[(i - 1) % len(COL)]); ys, xs = np.nonzero(m); lab.append((i, xs.mean(), ys.min()))
        im = im.astype(np.uint8)
        for i, x, y in lab:
            cv2.putText(im, str(i), (int(x) - 15, int(y) - 10), cv2.FONT_HERSHEY_SIMPLEX, 2, COL[(i - 1) % len(COL)], 5)
        cv2.putText(im, f'{c} f{t}', (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 5)
        row.append(cv2.resize(im, (a.width, a.width * 9 // 16)))
    rows.append(np.concatenate(row, 1))
cv2.imwrite(a.out, np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 85]); print(a.out)
