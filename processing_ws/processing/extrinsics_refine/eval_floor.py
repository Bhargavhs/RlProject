"""Triangulate all ma_2d landmarks with a calib and report foot height / body height / reproj error.
Usage: python eval_floor.py <ma_2d take dir> <calib yaml> [label]"""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'id_repair')); from repair_mask_ids import load_calib
d, calib = sys.argv[1:3]; cams = load_calib(calib); names = sorted(cams)
D = {c: np.load(f'{d}/{c}.npz') for c in names}; L = {c: D[c]['landmarks'] for c in names}; V = {c: D[c]['visibilities'] for c in names}
P = {c: cams[c]['K'] @ np.c_[cams[c]['R'].T, -cams[c]['R'].T @ cams[c]['C']] for c in names}
T, B, K, _ = L[names[0]].shape
Z = np.full((T, B, K), np.nan); err = []
for t in range(T):
    for b in range(B):
        M = np.stack([V[c][t, b] > 0.5 for c in names])  # (nc,K)
        ok = M.sum(0) >= 2
        for k in np.where(ok)[0]:
            A = []
            for i, c in enumerate(names):
                if M[i, k]: u, v = L[c][t, b, k, :2]; A += [u * P[c][2] - P[c][0], v * P[c][2] - P[c][1]]
            X = np.linalg.svd(np.array(A))[2][-1]; X = X / X[3]; Z[t, b, k] = X[2]
            for i, c in enumerate(names):
                if M[i, k]: p = P[c] @ X; err.append(np.linalg.norm(p[:2] / p[2] - L[c][t, b, k, :2]))
lab = sys.argv[3] if len(sys.argv) > 3 else os.path.basename(calib)
for b in range(B):
    lo = np.nanpercentile(Z[:, b], 1, axis=1); hi = np.nanpercentile(Z[:, b], 99, axis=1)
    print(f'[{lab}] body {b}: foot z median {np.nanmedian(lo):+.3f} m, head z p90 {np.nanpercentile(hi, 90):.3f} m, '
          f'standing height~{np.nanpercentile(hi - lo, 90):.2f} m')
print(f'[{lab}] reproj err median {np.median(err):.2f}px p90 {np.percentile(err, 90):.2f}px')
