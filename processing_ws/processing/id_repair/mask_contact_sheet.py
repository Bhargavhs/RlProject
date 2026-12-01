"""Ad-hoc: contact sheet of MaMMA ma_masks IDs over time (rows=cams, cols=frames).
Usage: python mask_contact_sheet.py <ma_masks take dir> <video dir> <out.png> [n_cols]"""
import sys, glob, os, re, cv2, numpy as np
mdir, vdir, out = sys.argv[1:4]; ncol = int(sys.argv[4]) if len(sys.argv) > 4 else 8
COL = {1: (0, 0, 255), 2: (0, 255, 0), 3: (255, 0, 0), 4: (0, 255, 255), 5: (255, 0, 255)}
cams = sorted(d for d in os.listdir(mdir) if d.startswith('cam_'))
n = len(glob.glob(f'{mdir}/{cams[0]}/masks/mask_*_01.png')) or 1
fids = np.linspace(0, n - 1, ncol).astype(int); rows = []
for c in cams:
    cap = cv2.VideoCapture(f'{vdir}/{c}.mp4'); tiles = []
    for f in fids:
        cap.set(1, f); im = cap.read()[1]
        for p in glob.glob(f'{mdir}/{c}/masks/mask_{f:04d}_*.png'):
            oid = int(re.search(r'_(\d+)\.png$', p).group(1)); m = cv2.imread(p, 0) > 0
            if m.sum() == 0: continue
            im[m] = (0.5 * im[m] + 0.5 * np.array(COL.get(oid, (255, 255, 255)))).astype(np.uint8)
            ys, xs = np.nonzero(m); cv2.putText(im, str(oid), (int(xs.mean()), int(ys.min()) + 40), 0, 2.5, COL.get(oid, (255, 255, 255)), 6)
        cv2.putText(im, f'{c} f{f}', (10, 50), 0, 1.6, (255, 255, 255), 4)
        tiles.append(cv2.resize(im, (480, 270)))
    rows.append(np.hstack(tiles))
cv2.imwrite(out, np.vstack(rows)); print('wrote', out)
