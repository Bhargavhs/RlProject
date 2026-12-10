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
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp
from mjlab.entity import Entity
from handover_rl.handsel import DATA_SUFFIX, get_robot_cfg
from handover_rl.env import B_RADIUS

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
MOT, GMR, OUT = f'{ROOT}/data/handover_motions', f'{ROOT}/data/handover_gmr', f'{ROOT}/data/handover_rl{DATA_SUFFIX}'
B_HALF = 0.125          # bottle half height (same size as the human's: don't shrink it for an easier grip)
MIN_SEG = 10            # holder segments shorter than this (50 fps frames) are tracking noise
LEAD, RAMP = 25, 15     # close the hand this many frames before the grasp, over this many frames
os.makedirs(OUT, exist_ok=True)
_ENT = Entity(get_robot_cfg())
JN = _ENT.joint_names
_M = _ENT.spec.compile(); _D = mujoco.MjData(_M)
_QA = {_M.joint(i).name: _M.jnt_qposadr[i] for i in range(_M.njnt)}
_FREE = [_M.joint(i).name for i in range(_M.njnt) if _M.jnt_type[i] == 0][0]
PAD_START = 50          # frames of still lead-in for a take whose first hold comes earlier than this
LIFT_START = 0.02       # a pickup starts once the bottle is this far above where it stood
HOLD_REACH = 0.15       # a hold counts only while the holding palm is this close to the tracked bottle centre
SNAP_GAP = 0.004        # bottle surface this far off the palm site
SNAP_RAMP = 10          # frames to blend the bottle onto the palm after a grasp / off it after a release


TABLE_H, TABLE_HALF = 0.725, (0.846, 0.375)   # scanned rolling table: height, half length / width (m)
SPOT_MARGIN = 0.12     # bottle spots stay this far inside the table edge (radius + room for the start/end offsets)


def body_points(mot, step=2):
    """Reference body positions of one robot, every step-th frame: (n, 3)."""
    a = _QA[_FREE]; qi = [(_QA[j], k) for k, j in enumerate(mot['joint_names']) if j in _QA]; out = []
    for t in range(0, len(mot['joint_pos']), step):
        _D.qpos[:] = 0; _D.qpos[a:a + 3] = mot['root_pos_w'][t]; _D.qpos[a + 3:a + 7] = mot['root_quat_w'][t]
        for adr, k in qi: _D.qpos[adr] = mot['joint_pos'][t, k]
        mujoco.mj_kinematics(_M, _D); out.append(_D.xpos[1:].copy())
    return np.concatenate(out)


def place_table(pts, s0, s1, top):
    """Table pose (centre xy, yaw, scale) that keeps both bottle spots on the top and the reference bodies out of
    the table: grid over yaw (+-30 deg around the start->end line) and a shift of the centre; cost = summed depth of
    body points that are inside the footprint below the top. Returns (pose, cost, cost of the plain centred pose)."""
    k = top / TABLE_H; hx, hy = TABLE_HALF[0] * k, TABLE_HALF[1] * k
    pts = pts[pts[:, 2] < top + 0.02][:, :2]; mid = (s0 + s1) / 2; y0 = np.arctan2(*(s1 - s0)[::-1])

    def cost(c, yaw):
        R_ = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
        sp = (np.stack([s0, s1]) - c) @ R_.T
        if (np.abs(sp) > [hx - SPOT_MARGIN, hy - SPOT_MARGIN]).any(): return np.inf
        l = (pts - c) @ R_.T; depth = np.minimum(hx - np.abs(l[:, 0]), hy - np.abs(l[:, 1]))
        return float(depth.clip(min=0).sum())
    base = cost(mid, y0); best = (base, mid, y0)
    for dy in np.radians(np.arange(-30, 31, 5)):
        yaw = y0 + dy; u = np.array([np.cos(yaw), np.sin(yaw)]); v = np.array([-u[1], u[0]])
        for a in np.arange(-0.4, 0.41, 0.05):
            for b in np.arange(-0.35, 0.36, 0.05):
                c = mid + a * u + b * v; cc = cost(c, yaw)
                if cc < best[0]: best = (cc, c, yaw)
    return (best[1], best[2], k), best[0], base


def palm_frames(mot, side):
    """Reference palm site position (T,3) and inward palm normal (T,3) of one robot motion."""
    T = len(mot['joint_pos']); P = np.zeros((T, 3)); N = np.zeros((T, 3)); n = -1.0 if side == 'left' else 1.0
    qi = [(_QA[j], k) for k, j in enumerate(mot['joint_names']) if j in _QA]; a = _QA[_FREE]
    sid = _M.site(f'{side}_hand_palm_site').id
    for t in range(T):
        _D.qpos[:] = 0; _D.qpos[a:a + 3] = mot['root_pos_w'][t]; _D.qpos[a + 3:a + 7] = mot['root_quat_w'][t]
        for adr, k in qi: _D.qpos[adr] = mot['joint_pos'][t, k]
        mujoco.mj_kinematics(_M, _D)
        P[t] = _D.site_xpos[sid]; N[t] = n * _D.site_xmat[sid].reshape(3, 3)[:, 1]
    return P, N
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
        # a take recorded from the pickup on (take_57: held from its first frames) gets a still lead-in: PAD_START
        # frames of its first pose with the bottle on the table, so the hand has time to close before the lift
        T0 = len(np.load(f'{MOT}/{t}_C.npz')['joint_pos']); fps0 = float(p['fps'])
        h50 = p['bottle_holder'][np.clip(np.round(np.arange(T0) / 50 * fps0).astype(int), 0, len(p['bottle_holder']) - 1)]
        pad = PAD_START if (h50 >= 0).any() and np.argmax(h50 >= 0) < PAD_START else 0
        if pad: print(f'{t}: first hold at frame {np.argmax(h50 >= 0)}: {pad}-frame still lead-in added')
        for n in ('C', 'H'):
            m = dict(np.load(f'{MOT}/{t}_{n}.npz'))
            assert list(m['joint_names']) == J29, (t, n)
            for k, v in list(m.items()):
                if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == T0 and k != 'joint_names':
                    lead = np.zeros_like(v[:pad]) if k.endswith('_vel') or 'vel' in k else np.repeat(v[:1], pad, 0)
                    m[k] = np.concatenate([lead, v])
            T = len(m['joint_pos'])
            for k in ('joint_pos', 'joint_vel'):
                full = np.zeros((T, len(JN)), np.float32)
                full[:, [JN.index(j) for j in J29]] = m[k]
                m[k] = full
            m['joint_names'] = np.array(JN)
            np.savez(f'{OUT}/{t}_{n}.npz', **m)
        fps = float(p['fps']); ts = np.arange(len(p['bottle_pos_w'])) / fps; tt = np.clip(np.arange(T) - pad, 0, None) / 50.0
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
        # A hold label can start before the reference hand gets to the bottle (take_09: H "holds" from frame 12, its
        # palm 59 cm away until frame ~30) or outlast it; snapping the bottle to that palm then teleports it. Trim each
        # hold to where the holding palm is within HOLD_REACH of the tracked bottle; drop holds it never reaches.
        mots = {n: np.load(f'{OUT}/{t}_{n}.npz') for n in ('C', 'H')}
        palms = {(r, s_): palm_frames(mots[n], side) for r, n in enumerate(('C', 'H')) for s_, side in enumerate(('left', 'right'))}
        trimmed = 0
        for r in range(2):
            on = hh[:, r] >= 0; cut = np.r_[0, np.nonzero(np.diff(on.astype(int)))[0] + 1, T]
            for a, b in zip(cut[:-1], cut[1:]):
                if not on[a]: continue
                d = np.array([np.linalg.norm(palms[(r, hh[f, r])][0][f] - pos[f]) for f in range(a, b)])
                ok = np.nonzero(d < HOLD_REACH)[0]
                a2, b2 = (a + ok[0], a + ok[-1] + 1) if len(ok) else (b, b)
                hh[a:a2, r] = -1; hh[b2:b, r] = -1; trimmed += (a2 - a) + (b - b2)
        # A hold that starts while the bottle still stands on the table (take_57 is recorded from the pickup on, held
        # from frame 0) starts only once the bottle has risen LIFT_START above its resting height: before that it rests,
        # so the episode starts with the bottle on the table and the hand gets its closing ramp.
        z0 = pos[0, 2]
        for r in range(2):
            on = hh[:, r] >= 0; cut = np.r_[0, np.nonzero(np.diff(on.astype(int)))[0] + 1, T]
            for a, b in zip(cut[:-1], cut[1:]):
                if not on[a] or pos[a, 2] > z0 + LIFT_START or ((hh[a, 1 - r] >= 0) if a < T else False): continue
                up = np.nonzero(pos[a:b, 2] > z0 + LIFT_START)[0]
                a2 = a + up[0] if len(up) else b
                hh[a:a2, r] = -1; trimmed += a2 - a
        c_on, h_on = hh[:, 0] >= 0, hh[:, 1] >= 0
        holder = np.where(c_on & h_on, 2, np.where(c_on, 0, np.where(h_on, 1, -1)))
        # while nobody holds, the bottle stands still (the tracked path drifts 5-15 cm on the table between holds)
        cut = np.r_[0, np.nonzero(np.diff(holder))[0] + 1, T]
        for a, b in zip(cut[:-1], cut[1:]):
            if holder[a] < 0: pos[a:b] = np.median(pos[a:b], 0)
        print(f'{t}: hold labels trimmed by {trimmed} frames (palm not within {HOLD_REACH * 100:.0f} cm of the bottle)')
        grip = grip_schedule(hh)
        # The retarget leaves the reference palm 1-2 cm from the bottle AXIS (inside a 3.6 cm-radius bottle): no
        # simulated hand can follow that. While a robot holds, put the bottle against its palm instead (centre one
        # radius + SNAP_GAP out along the palm normal); average when both hold; blend over SNAP_RAMP frames.
        snap = np.zeros_like(pos); wsum = np.zeros(T)
        for r, n in enumerate(('C', 'H')):
            for s_, side in enumerate(('left', 'right')):
                on = (hh[:, r] == s_).astype(float)
                if not on.any(): continue
                P, Nn = palms[(r, s_)]
                w = np.convolve(on, np.ones(SNAP_RAMP) / SNAP_RAMP, 'same')
                ax = R.from_quat(quat[:, [1, 2, 3, 0]]).apply([0, 0, 1])          # bottle axis
                Nh = Nn - (Nn * ax).sum(1, keepdims=True) * ax                    # palm normal, across the axis only
                Nh /= np.linalg.norm(Nh, axis=1, keepdims=True).clip(1e-6)
                snap += w[:, None] * (P + Nh * (B_RADIUS + SNAP_GAP)); wsum += w
        k = np.clip(wsum, 0, 1)
        moved = np.linalg.norm(snap / np.maximum(wsum, 1e-6)[:, None] - pos, axis=1)[wsum > 0.99]
        pos = np.where(wsum[:, None] > 0, (1 - k)[:, None] * pos + k[:, None] * snap / np.maximum(wsum, 1e-6)[:, None], pos)
        print(f'{t}: bottle snapped to the holding palm, moved {moved.mean() * 100:.1f} cm on average' if len(moved) else f'{t}: no holds')
        # a resting bottle stands where the hand will grasp it (the snapped spot at the next hold's start) or where it
        # was let go (the snapped spot at the last hold's end): the tracked spot is where the retargeted palm is, i.e.
        # inside the hand, and a reset there shoves the bottle away (take_57 starts with C's hand at the bottle)
        cut = np.r_[0, np.nonzero(np.diff(holder))[0] + 1, T]
        for a, b in zip(cut[:-1], cut[1:]):
            if holder[a] >= 0: continue
            src = b + SNAP_RAMP if b < T else (a - 1 if a > 0 else None)
            if src is not None: pos[a:b, :2] = pos[min(src, T - 1), :2]
        rest = pos[holder == -1] if (holder == -1).any() else pos[[0]]
        top = float(np.median(rest[:, 2])) - B_HALF
        span = np.r_[rest[:, :2], pos[[0, -1], :2]]   # the table also covers the final spot (end-offset goal)
        lo, hi = span.min(0) - 0.25, span.max(0) + 0.25
        pts = np.concatenate([body_points(mots[n]) for n in ('C', 'H')])
        (tc, tyaw, tk), c1, c0 = place_table(pts, pos[0, :2], pos[-1, :2], top)
        print(f'{t}: table placed, body overlap {c0:.1f} -> {c1:.1f} (summed depth, m)')
        np.savez(f'{OUT}/{t}_bottle.npz', table_c=tc.astype(np.float32), table_yaw=np.float32(tyaw),
                 table_k=np.float32(tk), pos=pos.astype(np.float32), quat=quat.astype(np.float32), holder=holder,
                 holder_hand=hh, grip=grip, table_top=top, table_xy=((lo + hi) / 2).astype(np.float32),
                 table_size=((hi - lo) / 2).astype(np.float32), fps=50.0)
        seg = np.r_[0, np.nonzero(np.diff(holder))[0] + 1]
        print(f'{t}: {T} frames, holder {[(int(i), int(holder[i])) for i in seg]}, table top {top:.3f}, '
              f'table {((hi - lo)).round(2)} m')


if __name__ == '__main__':
    main(sys.argv[1:] or sorted({os.path.basename(f)[:7] for f in glob.glob(f'{MOT}/take_*_C.npz')}))
