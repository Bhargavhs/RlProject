"""Build the residual-stage data for each take.

In:  data/handover_motions/take_XX_{C,H}.npz (29-joint SuperMimic motions, 50 fps)
     data/handover_gmr/take_XX/g1_pair.npz (bottle path in the robot world, holder labels, retarget fps)
Out: data/handover_rl/take_XX_{C,H}.npz  the motions with the 12 hand joints inserted (zeros), in the hands
                                         model's joint order, so mjlab's MotionCommand runs on the new robot
     data/handover_rl/take_XX_bottle.npz pos (T,3), quat (T,4) wxyz, holder (T,) -1/0 C/1 H/2 both,
                                         grip (T,2,2) closure weight per robot (C,H) x hand (left,right),
                                         table_top (scalar z), table_xy (2,) centre, table_size (2,) half extents
Run in the supermimic env:  cd supermimic && PYTHONPATH=.. uv run python ../handover_rl/prep.py [take_01 ...]
"""
import glob, os, sys
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp
from mjlab.entity import Entity
from handover_rl.handsel import DATA_SUFFIX, get_robot_cfg

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
MOT, GMR, OUT = f'{ROOT}/data/handover_motions', f'{ROOT}/data/handover_gmr', f'{ROOT}/data/handover_rl{DATA_SUFFIX}'
B_HALF = 0.125          # bottle half height (same size as the human's: don't shrink it for an easier grip)
MIN_SEG = 10            # holder segments shorter than this (50 fps frames) are tracking noise
LEAD, RAMP = 25, 15     # close the hand this many frames before the grasp, over this many frames
os.makedirs(OUT, exist_ok=True)
JN = Entity(get_robot_cfg()).joint_names
J29 = [n for n in JN if '_hand_' not in n]


def clean(h):
    h = h.copy()
    for _ in range(3):
        cut = np.r_[0, np.nonzero(np.diff(h))[0] + 1, len(h)]
        for a, b in zip(cut[:-1], cut[1:]):
            if b - a < MIN_SEG and a > 0:
                h[a:b] = h[a - 1]
    return h


def grip_schedule(hh):
    """hh (T,2) holding hand per robot (-1/0/1) -> (T,2,2) closure weight, closing LEAD frames early with a ramp
    and opening RAMP frames after the release."""
    T = len(hh); g = np.zeros((T, 2, 2), np.float32)
    for r in range(2):
        for s in range(2):
            on = (hh[:, r] == s).astype(np.float32)
            if not on.any(): continue
            w = on.copy()
            # ramp in before each onset (fully closed LEAD-RAMP frames early), out after each release
            on_s = np.nonzero(np.diff(np.r_[0, on]) > 0)[0]; off_s = np.nonzero(np.diff(np.r_[on, 0]) < 0)[0]
            for t0 in on_s:
                for k in range(1, LEAD + 1):
                    t = t0 - k
                    if t < 0: break
                    w[t] = max(w[t], np.clip((LEAD - k) / RAMP, 0.0, 1.0))
            for t1 in off_s:
                for k in range(1, RAMP + 1):
                    t = t1 + k
                    if t >= T: break
                    w[t] = max(w[t], 1.0 - k / RAMP)
            g[:, r, s] = w
    return g


def main(takes):
    for t in takes:
        p = np.load(f'{GMR}/{t}/g1_pair.npz')
        if 'bottle_pos_w' not in p: print(t, 'no bottle track: skipped'); continue
        for n in ('C', 'H'):
            m = dict(np.load(f'{MOT}/{t}_{n}.npz'))
            assert list(m['joint_names']) == J29, (t, n)
            T = len(m['joint_pos'])
            for k in ('joint_pos', 'joint_vel'):
                full = np.zeros((T, len(JN)), np.float32)
                full[:, [JN.index(j) for j in J29]] = m[k]
                m[k] = full
            m['joint_names'] = np.array(JN)
            np.savez(f'{OUT}/{t}_{n}.npz', **m)
        fps = float(p['fps']); ts = np.arange(len(p['bottle_pos_w'])) / fps; tt = np.arange(T) / 50.0
        pos = np.stack([np.interp(tt, ts, p['bottle_pos_w'][:, k]) for k in range(3)], 1)
        q = p['bottle_quat_w']; quat = Slerp(ts, R.from_quat(q[:, [1, 2, 3, 0]]))(np.clip(tt, 0, ts[-1])).as_quat()[:, [3, 0, 1, 2]]
        # bottle_pos_w is the bottle's BASE (bottle_traj 'pos'); the sim body sits at its centre, half a (scaled)
        # bottle height up along its axis, where retarget_rc_g1's contact fix put the hands
        pos = pos + R.from_quat(quat[:, [1, 2, 3, 0]]).apply([0, 0, B_HALF * float(p['root_scale'])])
        near = np.clip(np.round(tt * fps).astype(int), 0, len(ts) - 1)
        holder = clean(p['bottle_holder'][near].astype(int))
        cut = np.r_[0, np.nonzero(np.diff(holder))[0] + 1, T]
        for a, b in zip(cut[:-1], cut[1:]):   # a 'hold' in which the bottle sits still at table height is a mislabel
            if holder[a] >= 0 and np.ptp(pos[a:b], 0).max() < 0.05 and abs(pos[a:b, 2].mean() - pos[0, 2]) < 0.05: holder[a:b] = -1
        holder = clean(holder)
        hh = p['bottle_holder_hand'][near].astype(int)
        for r in range(2):   # a robot's hand only counts while the cleaned holder includes that robot
            holds = (holder == r) | (holder == 2)
            hh[~holds, r] = -1
            if holds.any() and (hh[holds, r] < 0).any():   # holder without a hand label: use its most common hand
                vals = hh[holds & (hh[:, r] >= 0), r]
                hh[holds & (hh[:, r] < 0), r] = np.bincount(vals).argmax() if len(vals) else 1
        grip = grip_schedule(hh)
        rest = pos[holder == -1] if (holder == -1).any() else pos[[0]]
        top = float(np.median(rest[:, 2])) - B_HALF
        span = np.r_[rest[:, :2], pos[[0, -1], :2]]   # the table also covers the final spot (end-offset goal)
        lo, hi = span.min(0) - 0.25, span.max(0) + 0.25
        np.savez(f'{OUT}/{t}_bottle.npz', pos=pos.astype(np.float32), quat=quat.astype(np.float32), holder=holder,
                 holder_hand=hh, grip=grip, table_top=top, table_xy=((lo + hi) / 2).astype(np.float32),
                 table_size=((hi - lo) / 2).astype(np.float32), fps=50.0)
        seg = np.r_[0, np.nonzero(np.diff(holder))[0] + 1]
        print(f'{t}: {T} frames, holder {[(int(i), int(holder[i])) for i in seg]}, table top {top:.3f}, '
              f'table {((hi - lo)).round(2)} m')


if __name__ == '__main__':
    main(sys.argv[1:] or sorted({os.path.basename(f)[:7] for f in glob.glob(f'{MOT}/take_*_C.npz')}))
