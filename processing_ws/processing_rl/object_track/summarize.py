"""Per-take metrics table for the bottle tracks (and table poses). Usage: python summarize.py take_01 ... > SUMMARY.md"""
import sys, numpy as np, os
from scipy.signal import savgol_filter
from bt_common import OUT
print('| take | N | IoU cam_1/2/3 (where visible) | frames lost | accel p95 (m/s^2) | jitter (mm) | palm-surface while held: median / p90 (cm) | holder sequence (C=0, H=1, both=2) | table IoU cam_1/2/3 |')
print('|---|---|---|---|---|---|---|---|---|')
for t in sys.argv[1:]:
    d = np.load(f'{OUT}/{t}/bottle_traj.npz'); raw = np.load(f'{OUT}/{t}/bottle_track_sam2.npz')
    W, iou = raw['vis_weight'], d['iou']; c = d['centre']; fps = float(d['fps']); N = len(c)
    vis = [(iou[:, k] * W[:, k]).sum() / max(W[:, k].sum(), 1e-6) for k in range(3)]
    wi = (W * iou).sum(1) / np.maximum(W.sum(1), 1e-6); lost = int(((wi < 0.5) | (W.sum(1) < 0.5)).sum())
    acc = np.linalg.norm(np.diff(c, 2, axis=0), axis=1) * fps ** 2
    jit = np.sqrt(np.mean(np.sum((c - savgol_filter(c, 9, 2, axis=0)) ** 2, 1))) * 1000
    h = d['holder']; D = d['palm_surface_dist'].min(1)
    held = np.concatenate([D[k][(h == k) | (h == 2)] for k in (0, 1)])
    seq, f = [], 0
    while f < N:
        g = f
        while g < N and h[g] == h[f]: g += 1
        seq.append(f'{"-" if h[f] < 0 else h[f]}[{f}-{g})'); f = g
    tp = f'{OUT}/{t}/table_pose.npz'
    tio = ' / '.join(f'{x:.2f}' for x in np.load(tp)['iou']) if os.path.exists(tp) else '-'
    print(f'| {t} | {N} | {" / ".join(f"{x:.2f}" for x in vis)} | {lost} | {np.percentile(acc, 95):.1f} | {jit:.1f} | '
          f'{np.median(held) * 100:.1f} / {np.percentile(held, 90) * 100:.1f} | {" ".join(seq)} | {tio} |')
