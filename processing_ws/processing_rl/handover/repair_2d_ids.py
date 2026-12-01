"""Re-match one camera's MaMMA 2D person slots to the 3D people seen by the other cameras (2026-11-17).

Why: on carry_table_test take_05 the mask ID repair left cam_2's IDs swapped for most of the take (cam_2 sees H's back in
front of C; it labelled H as C until ~frame 150). MaMMA's 3D fit of C then used H's 2D in cam_2, and later the
mostly hidden C; C's fitted body flipped front/back from frame ~157 (the robot turned ~90 deg).

Per frame: triangulate each body slot b from the reference cams (their slot b is trusted), reproject its landmarks into
the target cam, and compare with the target cam's slots (median px distance over landmarks visible in all). Assignment =
identity or swap, whichever is cheaper, median-filtered over time; a target slot farther than --max_px from its assigned
person is made invisible for that frame. All per-body arrays (landmarks, visibilities, contacts, floor_contacts) move
together. Writes the repaired take to ma_2d/<out_tag>/... and prepares ma_cap / ma_masks for that tag (copies), so
`python -m inference run --cfg full.yaml --out-tag <out_tag>` re-runs only ma_3d / ma_vis.

  python repair_2d_ids.py take_05 --ds rl_carry_table_test --tag rl --out_tag rl_fix --target cam_2 --refs cam_1 cam_3
N people (2026-11-28): with B > 2 slots the per-frame assignment is a Hungarian match of target slots to persons (unknown
cost = --max_px), smoothed by a sliding-window mode over the frame permutations (--win); B == 2 is unchanged.
--frames a:b restricts the re-matching to those frames (others keep the identity).
"""
import os as _rlp_os  # portable paths: see paths.env.example
_RLP_ROOT = _rlp_os.environ.get('RLP_ROOT') or _rlp_os.path.normpath(_rlp_os.path.join(_rlp_os.path.dirname(_rlp_os.path.abspath(__file__)), '../../..'))
import argparse, json, os, shutil, sys
import numpy as np
from scipy.ndimage import median_filter
sys.path.insert(0, f'{_RLP_ROOT}/processing_ws/processing/id_repair')
from repair_mask_ids import load_calib  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('take'); ap.add_argument('--ds', default='rl_carry_table_test'); ap.add_argument('--tag', default='rl')
ap.add_argument('--out_tag', default='rl_fix'); ap.add_argument('--target', default='cam_2'); ap.add_argument('--refs', nargs='+', default=['cam_1', 'cam_3'])
ap.add_argument('--max_px', type=float, default=60.0); ap.add_argument('--win', type=int, default=9)
ap.add_argument('--frames', default=None, help='a:b, only re-match these frames')
a = ap.parse_args()
M = f'{_RLP_ROOT}/mamma'
cams = load_calib(f'{M}/configs/examples/calib/{a.ds}.yaml')
src = f'{M}/output/ma_2d/{a.tag}/{a.ds}/{a.take}'
D = {c: dict(np.load(f'{src}/{c}.npz', allow_pickle=True)) for c in a.refs + [a.target]}
P = {c: cams[c]['K'] @ np.c_[cams[c]['R'].T, -cams[c]['R'].T @ cams[c]['C']] for c in D}
T, B = D[a.target]['landmarks'].shape[:2]


def predict(t, b):
    """Reprojection of body b (triangulated from the reference cams) into the target cam: (512, 2), valid (512,)."""
    L = [D[c]['landmarks'][t, b, :, :2] for c in a.refs]; V = np.stack([D[c]['visibilities'][t, b] > 0.5 for c in a.refs])
    ok = V.sum(0) >= 2
    out = np.full((L[0].shape[0], 2), np.nan)
    for k in np.flatnonzero(ok)[::2]:
        A = []
        for i, c in enumerate(a.refs):
            if V[i, k]: u, v = L[i][k]; A += [u * P[c][2] - P[c][0], v * P[c][2] - P[c][1]]
        h = np.linalg.svd(np.array(A))[2][-1]; p = P[a.target] @ h; out[k] = p[:2] / p[2]
    return out


cost = np.full((T, B, B), np.nan)   # [t, slot, person]
for t in range(T):
    pr = [predict(t, b) for b in range(B)]
    for s in range(B):
        vis = D[a.target]['visibilities'][t, s] > 0.5
        for b in range(B):
            m = vis & ~np.isnan(pr[b][:, 0])
            if m.sum() >= 10:
                cost[t, s, b] = np.median(np.linalg.norm(D[a.target]['landmarks'][t, s, m, :2] - pr[b][m], axis=1))
has = ~(np.isnan(cost).all((1, 2)))
fr = slice(None) if a.frames is None else slice(*map(int, a.frames.split(':')))
inwin = np.zeros(T, bool); inwin[fr] = True
if B == 2:
    c_id = np.nansum(np.stack([cost[:, 0, 0], cost[:, 1, 1]], 1), 1); c_sw = np.nansum(np.stack([cost[:, 0, 1], cost[:, 1, 0]], 1), 1)
    swap = (c_sw < c_id) & has & inwin
    swap = median_filter(swap.astype(int), size=a.win, mode='nearest').astype(bool)
    ORDER = [[1, 0] if sw else [0, 1] for sw in swap]
else:
    from scipy.optimize import linear_sum_assignment
    raw = []
    for t in range(T):
        if not (has[t] and inwin[t]): raw.append(tuple(range(B))); continue
        # unknown pairs (person not triangulable from the refs / slot empty) cost --max_px and the identity gets a 5 px
        # bonus, so a slot only moves to a person it matches within max_px (with 4 people many persons are seen by < 2
        # ref cams, and opposite ref cams share few visible landmarks)
        # a slot whose own person is unknown stays put (diagonal unknown -> 0): sparse ref triangulations of other
        # people are not evidence against it
        C = np.minimum(np.nan_to_num(cost[t], nan=a.max_px), a.max_px) - 5.0 * np.eye(B)
        C[np.isnan(np.diag(cost[t])), np.isnan(np.diag(cost[t]))] = 0.0
        si, bi = linear_sum_assignment(C)
        o = [0] * B
        for s_, b_ in zip(si, bi): o[b_] = int(s_)                               # person b sits in slot o[b]
        raw.append(tuple(o))
    h = a.win // 2; ORDER = []
    for t in range(T):
        w = raw[max(0, t - h): t + h + 1]; ORDER.append(list(max(set(w), key=w.count)))
    swap = np.array([o != list(range(B)) for o in ORDER])
print(f'{a.target}: swapped on {swap.sum()}/{T} frames; runs:', end=' ')
r = []
for i in np.flatnonzero(swap):
    if r and i == r[-1][1] + 1: r[-1][1] = i
    else: r.append([i, i])
print(r)
out = {k: (v.copy() if isinstance(v, np.ndarray) and v.ndim >= 2 and v.shape[:2] == (T, B) else v) for k, v in D[a.target].items()}
dropped = 0
for t in range(T):
    order = ORDER[t]
    for k, v in out.items():
        if isinstance(v, np.ndarray) and v.ndim >= 2 and v.shape[:2] == (T, B):
            v[t] = D[a.target][k][t, order]
    for s in range(B):   # person s now sits in slot s; drop it if it doesn't match
        cs = cost[t, order[s], s]
        if not np.isnan(cs) and cs > a.max_px:
            out['visibilities'][t, s] = 0; dropped += 1
print(f'slots dropped (> {a.max_px} px from their person): {dropped}')
dst = f'{M}/output/ma_2d/{a.out_tag}/{a.ds}/{a.take}'
if os.path.exists(dst): shutil.rmtree(dst)
shutil.copytree(src, dst)
np.savez(f'{dst}/{a.target}.npz', **out)
for stage in ('ma_cap', 'ma_masks'):
    s_, d_ = f'{M}/output/{stage}/{a.tag}/{a.ds}/{a.take}', f'{M}/output/{stage}/{a.out_tag}/{a.ds}/{a.take}'
    if not os.path.exists(d_):
        os.makedirs(os.path.dirname(d_), exist_ok=True)
        if stage == 'ma_masks': os.symlink(s_, d_)
        else: shutil.copytree(s_, d_)
chg = {}
for t, o in enumerate(ORDER):
    if o != list(range(B)): chg.setdefault(str(o), []).append(t)
json.dump(dict(target=a.target, refs=a.refs, swapped_runs=[[int(x), int(y)] for x, y in r], dropped=int(dropped),
               perms={k: [min(v), max(v), len(v)] for k, v in chg.items()}), open(f'{dst}/repair_2d_ids.json', 'w'), indent=1)
print('wrote', dst)
