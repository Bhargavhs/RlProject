"""Session + take boundaries from lens covers, on the exo frame index (the master timeline).

Protocol (hand_over_test format):
  * all cameras film the BitCode screen -> fit_timing.py gives display time for every camera frame
  * EgoCam_H covers its lens -> session START (first cover) / END (last cover)
  * EgoCam_C covers its lens -> take boundary (frames under the cover are dropped)
EgoCam_C covers go fully black (luma < 15). EgoCam_H's cover is a palm over the lens and only
dims the image, so H uses a relative threshold (luma < h_rel * 10 s running median).
A "take" is the span between consecutive boundaries; spans shorter than --min_take_s are dropped
(e.g. C keeping the lens covered right up to H's end cover).
Usage: python segment_takes.py <timing.json> <work dir with brightness_*.npy> <out takes.json>
Other cover roles (4-agent sessions, cams C/H/L/R): --session_cam X / --take_cam X choose which ego camera marks the
session / the takes; --session_dark (absolute luma threshold for the session cam) and --take_rel (relative threshold for
the take cam) switch the cover detector when the roles' cover style differs. Defaults = the hand_over_test protocol.
"""
import argparse, json
import numpy as np
from scipy.ndimage import median_filter
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exo_time import disp_to_exo as _d2e, exo_to_disp as _e2d, local_fps

ap = argparse.ArgumentParser()
ap.add_argument('timing'); ap.add_argument('work'); ap.add_argument('out')
ap.add_argument('--expect', type=int, default=10, help='expected #takes (warn if different)')
ap.add_argument('--c_dark', type=float, default=15.0)
ap.add_argument('--h_rel', type=float, default=0.8)
ap.add_argument('--min_cover_s', type=float, default=0.25)
ap.add_argument('--min_take_s', type=float, default=3.0)
ap.add_argument('--n_exo', type=int, default=5505, help='frames in every exo file (frame-locked); 5505 = hand_over_test')
ap.add_argument('--session_start', type=float, default=None, help='display s; use when H never covered at the start (carry_table_test)')
ap.add_argument('--pad_s', type=float, default=0.3, help='margin trimmed next to each boundary')
ap.add_argument('--session_cam', default='H', help='ego cam letter whose covers mark session start/end (default H)')
ap.add_argument('--take_cam', default='C', help='ego cam letter whose covers mark take boundaries (default C)')
ap.add_argument('--session_dark', type=float, default=None, help='absolute luma threshold for session covers (default: relative --h_rel)')
ap.add_argument('--take_rel', type=float, default=None, help='relative threshold for take covers (default: absolute --c_dark)')
a = ap.parse_args()
tm = json.load(open(a.timing)); ex = tm['exo']
N_EXO = a.n_exo  # frames in every exo file (frame-locked)


def runs(mask, fps, min_s, merge_s=0.3):
    d = np.diff(np.r_[0, mask.astype(int), 0]); s, e = np.where(d == 1)[0], np.where(d == -1)[0]
    out = []
    for x, y in zip(s, e):
        if out and x - out[-1][1] <= merge_s * fps: out[-1][1] = y
        else: out.append([x, y])
    return [(x / fps, y / fps) for x, y in out if (y - x) >= min_s * fps]


def ego_disp(n, t): return t + tm[n]['offset']           # ego camera seconds -> display seconds
def disp_to_exo(d): return float(_d2e(ex, d))             # display seconds -> exo frame (float, piecewise if fitted)


CN, HN = f'EgoCam_{a.take_cam}', f'EgoCam_{a.session_cam}'  # take-boundary cam ("C"), session cam ("H")
lc = np.load(f'{a.work}/brightness_{CN}.npy')[:, 0]
lh = np.load(f'{a.work}/brightness_{HN}.npy')[:, 0]
fc, fh = tm[CN]['fps'], tm[HN]['fps']
c_thr = a.take_rel * median_filter(lc, size=int(10 * fc), mode='nearest') if a.take_rel is not None else a.c_dark
c_cov = [(ego_disp(CN, s), ego_disp(CN, e)) for s, e in runs(lc < c_thr, fc, a.min_cover_s)]
h_thr = a.session_dark if a.session_dark is not None else a.h_rel * median_filter(lh, size=int(10 * fh), mode='nearest')
h_cov = [(ego_disp(HN, s), ego_disp(HN, e)) for s, e in runs(lh < h_thr, fh, a.min_cover_s)]
fmt = lambda L: [(round(s, 2), round(e, 2)) for s, e in L]
print(f'{HN} covers (display s):', fmt(h_cov)); print(f'{CN} covers (display s):', fmt(c_cov))
if a.session_start is not None:
    assert len(h_cov) >= 1, 'need an H cover at the session end'
    sess = (a.session_start, h_cov[-1][0])
else:
    assert len(h_cov) >= 2, 'need an H cover at session start and end'
    sess = (h_cov[0][1], h_cov[-1][0])
bounds = [sess[0]] + [x for c in c_cov if c[1] > sess[0] and c[0] < sess[1] for x in c] + [sess[1]]
segs = [(max(bounds[i], sess[0]), min(bounds[i + 1], sess[1])) for i in range(0, len(bounds) - 1, 2)]
dropped = [s for s in segs if s[1] - s[0] < a.min_take_s]
segs = [s for s in segs if s[1] - s[0] >= a.min_take_s]
print(f'session {sess[0]:.2f}-{sess[1]:.2f} display s -> {len(segs)} takes; dropped short spans {fmt(dropped)}')
if len(segs) != a.expect: print(f'WARNING: expected {a.expect} takes, found {len(segs)}')

takes = []
lo_anchor, hi_anchor = ex['sighted_frames']
for i, (s, e) in enumerate(segs):
    fs, fe = int(np.ceil(disp_to_exo(s + a.pad_s))), int(np.floor(disp_to_exo(e - a.pad_s)))
    assert 0 <= fs < fe <= N_EXO
    extrap_s = max(0, fe - hi_anchor, lo_anchor - fs) * ex['s']
    takes.append(dict(name=f'take_{i + 1:02d}', exo_start=fs, exo_end=fe, n_frames=fe - fs,
                      display_s=[s + a.pad_s, e - a.pad_s], dur_s=float(_e2d(ex, fe) - _e2d(ex, fs)), fps=local_fps(ex, fs, fe),
                      exo_timing_extrapolated_s=round(extrap_s, 1)))
    print(f'  take_{i + 1:02d}: exo frames {fs}-{fe} ({fe - fs} fr, {float(_e2d(ex, fe) - _e2d(ex, fs)):.1f} s, {local_fps(ex, fs, fe):.2f} fps)')
json.dump(dict(master='exo frame index (cam_1..3 frame-locked)', exo_real_fps=ex['real_fps'],
               session_display_s=list(sess), covers_display_s={HN: h_cov, CN: c_cov},
               dropped_short_spans=dropped, timing=tm, takes=takes), open(a.out, 'w'), indent=2)
