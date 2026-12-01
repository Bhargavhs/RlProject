"""Contact sheets of exo frames: one row per take (N evenly spaced frames), or one row per explicit frame list.
Single sequential decode pass (mpeg4 seeking is not frame-accurate).
Usage: python contact_sheet.py <video> <takes.json> <out prefix> [--n 8] [--rows_per_sheet 10] [--width 320]
       python contact_sheet.py <video> - <out prefix> --frames 100,200,300 ...   (one row, labelled by frame)
"""
import argparse, json
import cv2, numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('video'); ap.add_argument('takes'); ap.add_argument('out')
ap.add_argument('--n', type=int, default=8); ap.add_argument('--rows_per_sheet', type=int, default=10)
ap.add_argument('--width', type=int, default=320); ap.add_argument('--frames', default=None)
ap.add_argument('--only', default=None, help='comma-separated take names')
ap.add_argument('--crop', default=None, help='x0,y0,x1,y1 in source pixels')
a = ap.parse_args()
if a.frames:
    fl = [int(x) for x in a.frames.split(',')]
    rows = [(f'f{fl[i]}', fl[i:i + a.n]) for i in range(0, len(fl), a.n)]
else:
    T = json.load(open(a.takes))['takes']
    if a.only: T = [t for t in T if t['name'] in a.only.split(',')]
    rows = [(f"{t['name']} {t['exo_start']}-{t['exo_end']} {t['dur_s']:.1f}s",
             np.linspace(t['exo_start'], t['exo_end'] - 1, a.n).round().astype(int).tolist()) for t in T]
need = {f for _, fs in rows for f in fs}
cap = cv2.VideoCapture(a.video); got = {}; f = 0; last = max(need)
cr = [int(v) for v in a.crop.split(',')] if a.crop else None
h = int(a.width * ((cr[3] - cr[1]) / (cr[2] - cr[0]) if cr else 9 / 16))
while f <= last:
    ok = cap.grab()
    if not ok: break
    if f in need:
        _, im = cap.retrieve()
        if cr: im = im[cr[1]:cr[3], cr[0]:cr[2]]
        im = cv2.resize(im, (a.width, h))
        cv2.putText(im, str(f), (5, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1); got[f] = im
    f += 1
blank = np.zeros((h, a.width, 3), np.uint8)
for si in range(0, len(rows), a.rows_per_sheet):
    out = []
    for label, fs in rows[si:si + a.rows_per_sheet]:
        lab = np.zeros((22, a.width * a.n, 3), np.uint8)
        cv2.putText(lab, label, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        ims = [got.get(x, blank) for x in fs] + [blank] * (a.n - len(fs))
        out += [lab, np.hstack(ims)]
    p = f'{a.out}_{si // a.rows_per_sheet:02d}.jpg'; cv2.imwrite(p, np.vstack(out), [cv2.IMWRITE_JPEG_QUALITY, 85]); print(p)
