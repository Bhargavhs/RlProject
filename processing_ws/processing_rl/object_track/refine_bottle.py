"""Stage 4: trajectory refinement, holder labels and hand attachment -> bottle_traj.npz.

Unknowns per frame: bottle centre c (3) and axis a (3, renormalised after). Linear least squares (per coordinate):
  - stay near the stage-3 per-frame fit, weighted by its confidence (occlusion-aware multi-view IoU)
  - small 2nd differences (accel) for c and a
  - rest segments (nobody holding): c constant, upright if nearly upright, base on the floor if near it,
    or on the table top (session_table_pose.npz from fit_table.py) if near it
  - single-holder segments: low-confidence frames pulled to the pose rigidly attached to the holding hand
    (SMPL-X hand frame; the bottle-in-hand offset is the confidence-weighted mean over the segment)
Holder: palm centre (SMPL-X wrist + MCP joints) to bottle-surface distance with hysteresis (on < ON_M, off > OFF_M);
frames where the bottle moves but no palm is close are given to the nearest actor (SMPL-X hands are a few cm off).
Output <take>/bottle_traj.npz: pos (N,3) mesh-origin (base centre), quat_wxyz (N,4), T_world_obj (N,4,4), iou (N,3),
  holder (N,) -1 none / 0 C / 1 H / 2 both, holder_hand (N,2) -1 none / 0 left / 1 right per actor, rest (N,) bool,
  conf (N,), fps, exo_frames, centre (N,3), axis (N,3)
Usage: python refine_bottle.py take_XX [--in bottle_track_sam2.npz]
"""
import sys, argparse, numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation as Rot
from bt_common import *

ap = argparse.ArgumentParser(); ap.add_argument('take'); ap.add_argument('--inp', default='bottle_track_sam2.npz')
a_ = ap.parse_args(); out = f'{OUT}/{a_.take}'
Rw = np.load(f'{out}/{a_.inp}'); E = np.load(f'{EXPORT}/{a_.take}.npz')
fps = float(E['fps']); J = E['joints']; N = J.shape[1]; HZ = float(Rw['hz'])
cm, am, iou, W = Rw['centre'], Rw['axis'], Rw['iou'], Rw['vis_weight']
ON_M, OFF_M = 0.06, 0.10
SIG_C, SIG_A = 0.01, 0.03            # per-frame measurement std at full confidence (m, axis unit-vector)
ACC_C, ACC_A = 0.002, 0.006          # std of 2nd difference per frame (~24 fps)
SIG_REST, SIG_HAND = 0.0005, 0.01

wiou = (W * iou).sum(1) / np.maximum(W.sum(1), 1e-6)
nvis = (W > 0.5).sum(1)
conf = np.clip((wiou - 0.45) / 0.4, 0.0, 1.0) ** 2 * np.where(nvis >= 2, 1.0, 0.05)   # single view: depth/tilt ambiguous
conf = np.maximum(conf, 0.01)
PALM = palms(J)                       # (2 actors, 2 hands, N, 3)
HF = hand_frames(J)                   # (2, 2, N, 4, 4)


def surf_dist(c, a):
    """palm -> bottle surface distance (2,2,N), clamped to the axis segment"""
    v = PALM - c; s = np.clip((v * a).sum(-1), -HALF_LEN, HALF_LEN)
    return np.linalg.norm(v - s[..., None] * a, axis=-1) - RADIUS


def holders(c, a):
    d = surf_dist(c, a); dmin = d.min(1)        # (2 actors, N)
    on = np.zeros((2, N), bool)
    for k in range(2):
        s = False
        for f in range(N):
            s = dmin[k, f] < ON_M if not s else dmin[k, f] < OFF_M; on[k, f] = s
        # remove blips shorter than 4 frames
        f = 0
        while f < N:
            g = f
            while g < N and on[k, g] == on[k, f]: g += 1
            if g - f < 4 and f > 0 and g < N: on[k, f:g] = not on[k, f]
            f = g
    # a moving bottle is held (no throws here): SMPL-X palms can sit ~10-15 cm off the bottle while carrying, so
    # unlabelled moving frames go to the nearest actor (both if the other is also within OFF_M)
    v = np.r_[0, np.linalg.norm(np.diff(savgol_filter(c, 9, 2, axis=0), axis=0), axis=1)] * fps
    moving = np.convolve(v > 0.12, np.ones(5) / 5, 'same') > 0.5
    for f in np.where(moving & ~on.any(0))[0]:
        k = int(np.argmin(dmin[:, f])); on[k, f] = True
        if dmin[1 - k, f] < OFF_M: on[1 - k, f] = True
    h = np.full(N, -1); h[on[0] & ~on[1]] = 0; h[on[1] & ~on[0]] = 1; h[on[0] & on[1]] = 2
    f = 0                                      # relabel runs shorter than 4 frames with the preceding label
    while f < N:
        g = f
        while g < N and h[g] == h[f]: g += 1
        if g - f < 4 and f > 0: h[f:g] = h[f - 1]; on[:, f:g] = on[:, f - 1:f]
        elif f == 0 and g < N and g < 8 and h[f] >= 0 and h[g] == -1: h[f:g] = -1; on[:, f:g] = False   # touch at the start
        f = g
    f = 0                                      # unlabelled gap between two holds (bottle in the air): C->H gap = handover
    while f < N:
        g = f
        while g < N and h[g] == h[f]: g += 1
        base_z = c[f:g, 2] - HALF_LEN * a[f:g, 2]
        resting = np.median(v[f:g]) < 0.05 and (np.abs(base_z).max() < 0.04 or g - f > 15)
        if h[f] == -1 and f > 0 and g < N and h[f - 1] >= 0 and h[g] >= 0 and not resting:
            if h[f - 1] != h[g]: h[f:g] = 2; on[:, f:g] = True
            else: h[f:g] = h[f - 1]; on[:, f:g] = on[:, f - 1:f]
        f = g
    hand = np.where(on, d.argmin(1), -1).T    # (N,2)
    return h, hand, d


spd = np.r_[0, np.linalg.norm(np.diff(savgol_filter(cm, 9, 2, axis=0), axis=0), axis=1)] * fps
# segments helper
def segments(mask):
    segs = []; f = 0
    while f < N:
        if mask[f]:
            g = f
            while g < N and mask[g]: g += 1
            segs.append((f, g)); f = g
        else: f += 1
    return segs
import os
TOP = None
if os.path.exists(f'{OUT}/session_table_pose.npz'): TOP = TABLE_TOP_Z + float(np.load(f'{OUT}/session_table_pose.npz')['dh'])
rows_A, rows_b = [], []   # build A (r,N), b (r,3) for c; same for a
def add(cols, coefs, rhs, w):
    rows_A.append((cols, coefs, w)); rows_b.append(np.asarray(rhs, float) * w)

def solve(meas, sig_m, acc, extra):
    global rows_A, rows_b
    rows_A, rows_b = [], []
    for f in range(N): add([f], [1.0], meas[f], np.sqrt(conf[f]) / sig_m)
    for f in range(1, N - 1): add([f - 1, f, f + 1], [1.0, -2.0, 1.0], np.zeros(3), 1 / acc)
    extra()
    r = len(rows_A); I, Jc, V = [], [], []
    for i, (cols, coefs, w) in enumerate(rows_A):
        for cc, v in zip(cols, coefs): I.append(i); Jc.append(cc); V.append(v * w)
    A = sparse.csr_matrix((V, (I, Jc)), shape=(r, N)); b = np.stack(rows_b)
    AtA = (A.T @ A).tocsc(); return np.stack([spsolve(AtA, A.T @ b[:, k]) for k in range(3)], 1)

# pass 1: data + smoothness only; holders / rest from this smoothed track (raw single-view frames can be far off)
c1 = solve(cm, SIG_C, ACC_C, lambda: None); a1 = solve(am, SIG_A, ACC_A, lambda: None); a1 /= np.linalg.norm(a1, axis=1, keepdims=True)
hold, hand, d0 = holders(c1, a1)
rest = hold == -1          # an unheld bottle rests (no throws; moving unheld frames were given to the nearest actor)
rest_segs = [s_ for s_ in segments(rest) if s_[1] - s_[0] >= 5]
rest = np.zeros(N, bool)
for s_, e_ in rest_segs: rest[s_:e_] = True
# --- hand attachment targets for single-holder segments
c_hand = np.full((N, 3), np.nan); a_hand = np.full((N, 3), np.nan); ramp = np.zeros(N); RAMP = 8
for k in (0, 1):
    for s, e in segments(hold == k):
        hh = np.bincount(hand[s:e, k][hand[s:e, k] >= 0], minlength=2).argmax()
        Tf = HF[k, hh, s:e]; Rinv = np.transpose(Tf[:, :3, :3], (0, 2, 1))
        pl = np.einsum('nij,nj->ni', Rinv, cm[s:e] - Tf[:, :3, 3]); al = np.einsum('nij,nj->ni', Rinv, am[s:e])
        w = conf[s:e][:, None]; pl = (w * pl).sum(0) / w.sum(); al = (w * al).sum(0); al /= np.linalg.norm(al)
        c_hand[s:e] = np.einsum('nij,j->ni', Tf[:, :3, :3], pl) + Tf[:, :3, 3]
        a_hand[s:e] = np.einsum('nij,j->ni', Tf[:, :3, :3], al)
        k_ = np.arange(s, e); ramp[s:e] = np.clip(np.minimum(k_ - s + 1, e - k_) / RAMP, 0, 1)   # blend at grasp / release

def extra_c():
    for s, e in rest_segs:
        for f in range(s, e - 1): add([f, f + 1], [1.0, -1.0], np.zeros(3), 1 / SIG_REST)
        if conf[s:e].mean() < 0.2:   # rest seen in < 2 views: anchor to the neighbouring well-observed frames
            nb = [g for g in list(range(e, min(N, e + 4))) + list(range(max(0, s - 4), s)) if conf[g] > 0.3]
            if nb:
                tgt = np.median(cm[nb], 0)
                for f in range(s, e): add([f], [1.0], tgt, 1 / 0.01)
                print(f'rest [{s},{e}) low confidence: anchored to frames {nb}')
    for f in range(N):
        if not np.isnan(c_hand[f, 0]): add([f], [1.0], c_hand[f], ramp[f] * (1 - conf[f]) / SIG_HAND)

def extra_a():
    for s, e in rest_segs:
        ma = am[s:e].mean(0); ma /= np.linalg.norm(ma)
        bz = np.median(cm[s:e, 2]) - HALF_LEN          # base height if upright
        on_support = abs(bz) < 0.08 or (TOP is not None and abs(bz - TOP) < 0.08)
        if ma[2] > np.cos(np.radians(12)) or on_support:   # resting at floor / table height = standing upright
            for f in range(s, e): add([f], [1.0], [0, 0, 1.0], 1 / 0.002)
        else:
            for f in range(s, e - 1): add([f, f + 1], [1.0, -1.0], np.zeros(3), 1 / 0.002)
    for f in range(N):
        if not np.isnan(a_hand[f, 0]): add([f], [1.0], a_hand[f], ramp[f] * (1 - conf[f]) / 0.05)

c = solve(cm, SIG_C, ACC_C, extra_c); a = solve(am, SIG_A, ACC_A, extra_a); a /= np.linalg.norm(a, axis=1, keepdims=True)
# rest on the floor: base at z=0 if within 4 cm
for s, e in rest_segs:
    base = c[s:e, 2] - HALF_LEN * a[s:e, 2]
    if abs(np.median(base)) < 0.04 and a[s:e, 2].mean() > 0.97: c[s:e, 2] -= np.median(base)

# rest on the (static) table: base on its top if within 8 cm and inside the footprint
import os
TPF = f'{OUT}/session_table_pose.npz'
if os.path.exists(TPF):
    TP = np.load(TPF); Ti = np.linalg.inv(TP['T_world_obj']); top = TABLE_TOP_Z + float(TP['dh'])
    for s, e in rest_segs:
        base = c[s:e] - HALF_LEN * a[s:e]; q = (Ti @ np.c_[base, np.ones(e - s)].T).T
        if abs(np.median(base[:, 2]) - top) < 0.08 and np.all(np.abs(np.median(q[:, :2], 0)) < TABLE_HALF_XY) and a[s:e, 2].mean() > 0.97:
            c[s:e, 2] += top - np.median(base[:, 2]); print(f'rest [{s},{e}) snapped onto the table top (moved {(top - np.median(base[:, 2])) * 100:+.1f} cm)')
# rotations with continuous spin (spin fixed: mesh +x starts pointing along world +x projected)
def R_from_axis(ax, R_prev):
    z = R_prev[:, 2]; v = np.cross(z, ax); s = np.linalg.norm(v)
    if s < 1e-9: return R_prev.copy()
    return Rot.from_rotvec(v / s * np.arctan2(s, np.clip(z @ ax, -1, 1))).as_matrix() @ R_prev
Rs = np.zeros((N, 3, 3)); Rs[0] = R_from_axis(a[0], np.eye(3))
for f in range(1, N): Rs[f] = R_from_axis(a[f], Rs[f - 1])
T = np.tile(np.eye(4), (N, 1, 1)); T[:, :3, :3] = Rs; T[:, :3, 3] = c - a * HZ
hold2, hand2, d2 = holders(c, a)
q = Rot.from_matrix(Rs).as_quat(); q_wxyz = np.c_[q[:, 3], q[:, :3]]

# metrics
acc = np.linalg.norm(np.diff(c, 2, axis=0), axis=1) * fps ** 2
acc_raw = np.linalg.norm(np.diff(cm, 2, axis=0), axis=1) * fps ** 2
jit = lambda x: np.sqrt(np.mean(np.sum((x - savgol_filter(x, 9, 2, axis=0)) ** 2, 1))) * 1000
held_d = [d2[k].min(0)[hold2 == k] for k in (0, 1)]
held_any = np.concatenate([d2[k].min(0)[(hold2 == k) | (hold2 == 2)] for k in (0, 1)])
lost = int((wiou < 0.5).sum())
print(f'holder frames: none {np.sum(hold2 == -1)}, C {np.sum(hold2 == 0)}, H {np.sum(hold2 == 1)}, both {np.sum(hold2 == 2)}; rest frames {rest.sum()} in {len(rest_segs)} segs')
print(f'holder sequence: {[(int(h), s, e) for h in (-1, 0, 1, 2) for s, e in segments(hold2 == h)]}')
print(f'accel p95 raw {np.percentile(acc_raw, 95):.1f} -> refined {np.percentile(acc, 95):.1f} m/s^2; jitter raw {jit(cm):.1f} -> {jit(c):.1f} mm')
print(f'palm-surface dist while held: median {np.median(held_any) * 100 if len(held_any) else np.nan:.1f} cm, min {held_any.min() * 100 if len(held_any) else np.nan:.1f} cm, p90 {np.percentile(held_any, 90) * 100 if len(held_any) else np.nan:.1f} cm')
print(f'mean |correction| {np.linalg.norm(c - cm, axis=1).mean() * 100:.1f} cm; frames weighted IoU<0.5: {lost}; mean IoU/cam {iou.mean(0).round(3)}')
np.savez(f'{out}/bottle_traj.npz', pos=T[:, :3, 3], quat_wxyz=q_wxyz, T_world_obj=T, iou=iou, holder=hold2, holder_hand=hand2,
         rest=rest, conf=conf, fps=fps, exo_frames=E['exo_frames'], centre=c, axis=a, palm_surface_dist=d2,
         mesh=MESH + ' (metres, origin base centre, +z to lid)',
         actor_names=E['actor_names'], spin_note='spin about the bottle axis is unobservable; kept continuous from identity')
print('wrote', f'{out}/bottle_traj.npz')
