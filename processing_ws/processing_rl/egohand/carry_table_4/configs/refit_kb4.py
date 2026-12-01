"""Monotone KB4 refit for the 2026-11-25 GoPro calibrations (EgoCam_L / R).
Their KB4 polynomial r(theta) folds inside the image (L peaks at ~70 deg, R at ~60 deg; R's r(90 deg) < 0), so EgoHand's
KB4 unprojection (valid only for r < r(90 deg) on a monotone branch) rejects nearly every hand box ('Cannot undistort this
bounding box'). Refit 4 coefficients: own model for theta <= T_OWN (inside the calibration's support; L/R/C agree within
~0.5% there), the old GoPro C model's shape beyond T_C (scaled to be continuous at T_OWN), least squares.
python refit_kb4.py <in kb4 json> <out kb4 json> <reference kb4 json (C)>"""
import json, sys
import numpy as np
T_OWN, T_C = np.deg2rad(50), np.deg2rad(55)
src, dst, ref = sys.argv[1:4]
d = json.load(open(src)); kr = json.load(open(ref))
r = lambda k, t: t * np.polyval(np.r_[1.0, k][::-1], t * t)
k0 = np.array(d['distortion_coefficients']); kc = np.array(kr['distortion_coefficients'])
t1 = np.linspace(0, T_OWN, 200); t2 = np.linspace(T_C, np.pi / 2, 100)
s = r(k0, T_OWN) / r(kc, T_OWN)
T = np.r_[t1, t2]; Y = np.r_[r(k0, t1), s * r(kc, t2)]; w = np.r_[np.full(len(t1), 10.0), np.ones(len(t2))]
A = np.stack([T ** (2 * i + 3) for i in range(4)], 1)          # r - theta = sum k_i theta^(2i+3)
k = np.linalg.lstsq(A * w[:, None], (Y - T) * w, rcond=None)[0]
f = max(d['camera_matrix']['matrix_3x3'][0][0], d['camera_matrix']['matrix_3x3'][1][1])
tt = np.linspace(0, np.pi / 2, 1000)
print('max |dr| px for theta<=50deg:', round(float(np.abs(r(k, t1) - r(k0, t1)).max() * f), 3),
      '| 50-70deg vs C shape (px):', round(float(np.abs(r(k, np.deg2rad(np.linspace(55, 70, 50))) - s * r(kc, np.deg2rad(np.linspace(55, 70, 50)))).max() * f), 2),
      '| monotone to 90deg:', bool((np.diff(r(k, tt)) > 0).all()), '| r(90deg):', round(float(r(k, np.pi / 2)), 3))
d['distortion_coefficients'] = k.tolist()
d['note'] = (d.get('note', '') + ' | ' if d.get('note') else '') + f'KB4 coefficients REFIT (monotone): own model <= 50 deg, ' \
            f'EgoCam_C shape (x{s:.4f}) >= 55 deg; original {k0.tolist()} (refit_kb4.py)'
json.dump(d, open(dst, 'w'), indent=1)
print(dst, k.round(5))
