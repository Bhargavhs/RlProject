"""Stage 4: clean robot trajectory + grasp timing, written into the take export (export world: z + floor_shift).
- rest: frames before lift-off / after set-down are locked to one floor pose (wheels at z=0, level), the median of
  the raw x, y, yaw over those frames; lift-off = first frame the raw pose is > 2 cm above the floor or > 3 cm away
  from the start pose (mirror for set-down).
- moving part: Savitzky-Golay (9 frames, order 2) on position and on sign-continuous quaternions, eased into the
  rest poses over 4 frames.
- contact: palm (mean of wrist + 4 knuckles) to the nearest robot mesh vertex, hysteresis on < 6 cm / off > 10 cm,
  per actor and hand. grasp onset / release = first / last contact frame of each actor.
Adds keys robot_* to export/<session>/<take>.npz. Usage: python rc_refine.py take_XX"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rc_common import *
from scipy.signal import savgol_filter
from scipy.spatial import cKDTree
take = sys.argv[1]; out = f'{OUT}/{take}'
raw = np.load(f'{out}/track_raw.npz'); T = raw['T_world_obj'].copy(); N = len(T)
J, dz, d = load_take(take); P = palms(J)
pos = T[:, :3, 3]; yaw = np.array([np.arctan2(t[1, 0], t[0, 0]) for t in T])
moved0 = (pos[:, 2] > 0.03) | (np.linalg.norm(pos[:, :2] - pos[0, :2], axis=1) > 0.06)
moved1 = (pos[:, 2] > 0.03) | (np.linalg.norm(pos[:, :2] - pos[-1, :2], axis=1) > 0.06)
a = int(np.argmax(moved0)); b = N - 1 - int(np.argmax(moved1[::-1]))           # first / last moving frame
assert a < b, (a, b)


def rest_pose(fr):
    x, y = np.median(pos[fr, 0]), np.median(pos[fr, 1]); yy = np.angle(np.mean(np.exp(1j * yaw[fr])))
    return T_rest(x, y, yy)


Ta, Tb = rest_pose(np.arange(0, a)) if a > 0 else T[0], rest_pose(np.arange(b + 1, N)) if b < N - 1 else T[-1]
q = Rot.from_matrix(T[:, :3, :3]).as_quat()
for i in range(1, N):
    if q[i] @ q[i - 1] < 0: q[i] = -q[i]
mv = np.arange(a, b + 1)
# weighted least squares with an acceleration prior; weight from the multi-view IoU (low-IoU frames follow neighbours)
wt = np.clip((np.nanmean(raw['iou'], 1) - 0.45) / 0.25, 0.03, 1.0)[mv]
def wls(Y, lam):
    n = len(Y); D2 = np.zeros((n - 2, n))
    for i in range(n - 2): D2[i, i:i + 3] = [1, -2, 1]
    A = np.diag(wt) + lam * D2.T @ D2; return np.linalg.solve(A, wt[:, None] * Y)
if len(mv) >= 5:
    pos[mv] = wls(pos[mv], 8.0); q[mv] = wls(q[mv], 8.0)
q /= np.linalg.norm(q, axis=1, keepdims=True)
Ts = np.stack([make_T(Rot.from_quat(q[i]).as_matrix(), pos[i]) for i in range(N)])
Ts[:a] = Ta; Ts[b + 1:] = Tb
for i in range(4):   # ease the first / last moving frames out of / into the rest pose
    for f, Tr in ((a + i, Ta), (b - i, Tb)):
        if a <= f <= b:
            wgt = (i + 1) / 5
            qr = Rot.from_matrix(np.stack([Tr[:3, :3], Ts[f][:3, :3]]))
            from scipy.spatial.transform import Slerp
            R_ = Slerp([0, 1], qr)([wgt]).as_matrix()[0]
            Ts[f] = make_T(R_, (1 - wgt) * Tr[:3, 3] + wgt * Ts[f][:3, 3])
low = np.concatenate([Ts[f][:3, :3] @ np.zeros(3) + 0 for f in range(0)] or [np.zeros(1)])
# floor: lowest vertex never below 0
ALLV = np.concatenate(list(PARTS.values()))
for f in range(N):
    zmin = (ALLV @ Ts[f][:3, :3].T + Ts[f][:3, 3])[:, 2].min()
    if zmin < 0: Ts[f][2, 3] -= zmin
# contact
Vfull = []
for l in open(MESH):
    if l.startswith('v '): Vfull.append(list(map(float, l.split()[1:4])))
Vfull = np.array(Vfull)[::4]
dist = np.zeros((2, 2, N))
for f in range(N):
    tree = cKDTree(Vfull @ Ts[f][:3, :3].T + Ts[f][:3, 3])
    dist[:, :, f] = tree.query(P[:, :, f].reshape(-1, 3))[0].reshape(2, 2)
on = np.zeros((2, 2, N), bool)
for a_ in range(2):
    for h in range(2):
        s = False
        for f in range(N):
            dd = dist[a_, h, f]; s = dd < 0.06 if not s else dd < 0.10; on[a_, h, f] = s
held = on.any(1)                                                     # (2 actors, N)
onset = np.array([int(np.argmax(held[i])) if held[i].any() else -1 for i in range(2)])
release = np.array([int(N - 1 - np.argmax(held[i][::-1])) if held[i].any() else -1 for i in range(2)])
# export world
Te = Ts.copy(); Te[:, 2, 3] += dz
qe = Rot.from_matrix(Te[:, :3, :3]).as_quat(); qe = np.c_[qe[:, 3], qe[:, :3]]
D = dict(np.load(f'{EXPORT}/{take}.npz', allow_pickle=True))
D.update(robot_T_world_obj=Te, robot_pos=Te[:, :3, 3], robot_quat_wxyz=qe, robot_rest=np.r_[np.ones(a, bool), np.zeros(b - a + 1, bool), np.ones(N - 1 - b, bool)],
         robot_liftoff=np.int64(a), robot_setdown=np.int64(b), robot_iou=raw['iou'], robot_palm_dist=dist.astype(np.float32),
         robot_contact=on, robot_grasp_onset=onset, robot_release=release,
         robot_mesh=np.array('object_scans/x3_robot/x3_v2_robot.obj (metres, Z-up, origin = floor under the chassis centre, wheels at z=0)'))
np.savez(f'{EXPORT}/{take}.npz', **D)
np.savez(f'{out}/track.npz', T_world_obj=Ts, palm_dist=dist, contact=on, liftoff=a, setdown=b, onset=onset, release=release)
sp = np.linalg.norm(np.diff(Te[:, :3, 3], axis=0), axis=1) * float(d['fps'])
print(f'{take}: N {N} lift-off {a} set-down {b} | grasp onset C {onset[0]} H {onset[1]} | release C {release[0]} H {release[1]} | '
      f'max height {Te[:, 2, 3].max():.2f} m, travel {np.linalg.norm(Te[-1, :2, 3] - Te[0, :2, 3]):.2f} m, peak speed {sp.max():.2f} m/s | '
      f'IoU {np.nanmean(raw["iou"], 0).round(2)} | palm dist while held p50 {np.median(dist[on]) * 100:.1f} cm')
