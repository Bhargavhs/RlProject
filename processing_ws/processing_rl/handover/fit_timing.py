"""Timing model: display time (BitCode seconds) as a function of each camera's frame index.

Why not bitcode-align's own fit: the exo webcams (cam_1..3) are stamped 30 fps CFR but really
capture ~23.8 fps (variable), so the counter advances ~1.27 s per video second and bitcode-align's
slope~1 RANSAC rejects almost every decode. The three exo files share a frame index (frame-locked
recorder: identical frame counts, one line fits all three cams' sightings), so they are fitted
jointly: display = s*frame + o. Ego GoPros: true 29.97 fps, display = frame/fps + offset (median).
Usage: python fit_timing.py <decodes dir from bitcode-align --dump-decodes> <out timing.json> [--ego C,H,L,R]
  --ego: ego camera letters (EgoCam_<X>_decodes.csv); default C,H (2-agent sessions).
"""
import argparse, json
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('dec'); ap.add_argument('out')
ap.add_argument('--ego', default='C,H', help='comma-separated ego camera letters (default C,H)')
_a = ap.parse_args()
dec, out = _a.dec, _a.out
EXO, EGO = ['cam_1', 'cam_2', 'cam_3'], {f'EgoCam_{x}': 30000 / 1001 for x in _a.ego.split(',')}
load = lambda n: np.loadtxt(f'{dec}/{n}_decodes.csv', delimiter=',', ndmin=2)
res = {}
F, D = [], []
for n in EXO:
    d = load(n); F += list(np.round(d[:, 0] * 30)); D += list((d[:, 1] + 0.5) / 30)
F, D = np.array(F), np.array(D)
m = np.ones(len(F), bool)
for _ in range(5):
    p = np.polyfit(F[m], D[m], 1); r = D - np.polyval(p, F); m = np.abs(r) < max(0.1, 3 * np.std(r[m]))
res['exo'] = dict(cams=EXO, s=p[0], o=p[1], real_fps=1 / p[0], n=int(m.sum()),
                  resid_ms_p5_p95=(np.percentile(r[m], [5, 95]) * 1e3).round(0).tolist(),
                  sighted_frames=[int(F.min()), int(F.max())],
                  note='display_s = s*frame + o; anchored only inside sighted_frames, extrapolated elsewhere')
# Piecewise model (the exo rate wanders, 23.1-23.8 fps on carry_table_test): one line per (cam, sighting cluster),
# its endpoints become knots; display time is linearly interpolated between knots (exo_time.py).
CF = np.concatenate([[n] * len(load(n)) for n in EXO]); knots = []
for n in EXO:
    sel = (CF == n) & m; f_ = np.sort(F[sel])
    if not len(f_): continue
    cuts = np.flatnonzero(np.diff(f_) > 300)  # >~12 s without a sighting = a new cluster
    for g in np.split(f_, cuts + 1):
        if len(g) < 10 or g[-1] - g[0] < 24: continue
        mm = sel & (F >= g[0]) & (F <= g[-1]); q = np.polyfit(F[mm], D[mm], 1)
        knots += [(g[0], np.polyval(q, g[0])), (g[-1], np.polyval(q, g[-1]))]
knots.sort()
if len(knots) >= 4 and np.all(np.diff([k[1] for k in knots]) > 0):
    kf, kd = np.array(knots).T
    rp = D[m] - np.interp(F[m], kf, kd)
    res['exo'].update(knots_f=kf.tolist(), knots_d=kd.tolist(),
                      knots_resid_ms_p5_p95=(np.percentile(rp, [5, 95]) * 1e3).round(0).tolist())
else: print('piecewise exo fit skipped (knots not monotone or too few clusters)')
for n, fps in EGO.items():
    d = load(n); t = np.round(d[:, 0] * fps) / fps; D = (d[:, 1] + 0.5) / 30
    off = np.median(D - t); r = D - t - off
    res[n] = dict(fps=fps, offset=float(off), resid_ms_p5_p95=(np.percentile(r, [5, 95]) * 1e3).round(0).tolist(),
                  n=len(t), sighted_s=[float(t.min()), float(t.max())], note='display_s = frame/fps + offset')
json.dump(res, open(out, 'w'), indent=2)
print(json.dumps(res, indent=1))
