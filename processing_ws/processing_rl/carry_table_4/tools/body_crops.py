"""Cross-take identity sheet: rows = takes, cols = exported body_i; each cell = the body's ID-repaired mask crop
(background dimmed) from every exo camera, at the frame where that mask is largest, so clothing can be compared.
  python body_crops.py <export dir> <out.jpg> --takes take_29,take_30 [--frac 0.15]
"""
import os as _rlp_os  # portable paths: see paths.env.example
_RLP_ROOT = _rlp_os.environ.get('RLP_ROOT') or _rlp_os.path.normpath(_rlp_os.path.join(_rlp_os.path.dirname(_rlp_os.path.abspath(__file__)), '../../../..'))
import argparse, json
import cv2, numpy as np, sys
sys.path.insert(0, f'{_RLP_ROOT}/processing_ws/processing/id_repair')
from repair_mask_ids import load_calib  # noqa: E402
M = f'{_RLP_ROOT}/mamma'; DS = 'rl_carry_table_4_agent_test'
ap = argparse.ArgumentParser(); ap.add_argument('exp'); ap.add_argument('out'); ap.add_argument('--takes', required=True)
ap.add_argument('--at', default=None, help='comma-separated take fractions: one row per (take, fraction), mask picked within +-10%% of it'); ap.add_argument('--h', type=int, default=220)
a = ap.parse_args()
cams = load_calib(f'{M}/configs/examples/calib/{DS}.yaml'); CN = ['cam_1', 'cam_2', 'cam_3']
import glob, os, re
rows = []
jobs = [(tk, None) for tk in a.takes.split(',')] if a.at is None else [(tk, float(f)) for tk in a.takes.split(',') for f in a.at.split(',')]
for tk, fr in jobs:
    E = np.load(f'{a.exp}/{tk}.npz'); mb = E['mamma_body_ids']; md = f'{M}/output/ma_masks/rl/{DS}/{tk}'
    cells = []
    for b in range(len(mb)):
        crops = []
        for c in CN:
            fs = glob.glob(f'{md}/{c}/masks/mask_*_{mb[b] + 1:02d}.png')
            if fr is not None:
                N = E['joints'].shape[1]; fs = [f for f in fs if abs(int(re.search(r'mask_(\d+)_', f).group(1)) - fr * (N - 1)) <= 0.1 * N]
            best = max(fs, key=os.path.getsize) if fs else None   # PNG size ~ mask area/complexity
            if best is None: crops.append(np.zeros((a.h, int(a.h * 0.6), 3), np.uint8)); continue
            t = int(re.search(r'mask_(\d+)_', best).group(1)); m = cv2.imread(best, 0) > 0
            cap = cv2.VideoCapture(f'{M}/data/{DS}/{tk}/videos/{c}.mp4')
            for _ in range(t + 1): ok, im = cap.read()
            im = im.copy(); im[~m] = im[~m] // 4
            ys, xs = np.nonzero(m); cr = im[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            cr = cv2.resize(cr, (int(a.h * 0.6), a.h)); cv2.putText(cr, f'{c[-1]}:{t}', (3, a.h - 6), 0, 0.5, (0, 255, 0), 1)
            crops.append(cr)
        cell = np.concatenate(crops, 1); cv2.putText(cell, f'{tk} {E["actor_names"][b]} (mamma {mb[b]})', (5, 18), 0, 0.55, (0, 255, 255), 2)
        cells.append(np.pad(cell, ((0, 0), (0, 8), (0, 0))))
    rows.append(np.concatenate(cells, 1))
cv2.imwrite(a.out, np.concatenate(rows, 0)); print(a.out)
