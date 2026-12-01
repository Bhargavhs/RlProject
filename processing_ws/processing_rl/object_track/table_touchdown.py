"""Put the table back on the floor at the set-down (carry_table_test, 2026-11-17).

Physical rule (user, 2026-11-17): EVERY take ends with the table resting on the floor; only the time of the touchdown
is unknown. The silhouette track plateaus
a few cm up after the set-down (the legs hide the base; the height bias is constant), so the rest is imposed here:
  * touchdown frame = end of the final descent (lowest-caster vertical speed back to ~0 after the last carry plateau),
    unless --touchdown is given; descent start = where that descent began (--lower_start);
  * from the touchdown on: level (roll = pitch = 0), casters on the floor, x / y / yaw from the track (smoothed);
  * over the descent: the height correction and the levelling ramp in (smoothstep), so the motion stays continuous.
Rewrites <OUT>/<take>/table_traj.npz (keeps the input as table_traj_pre_touchdown.npz) and adds touchdown, lower_start.

  RL_SESSION=carry_table_test python table_touchdown.py take_05 [--touchdown 182 --lower_start 156]
"""
import argparse, os, shutil
import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation as Rot, Slerp
from bt_common import OUT

ap = argparse.ArgumentParser(); ap.add_argument('take')
ap.add_argument('--touchdown', type=int, default=None); ap.add_argument('--lower_start', type=int, default=None)
ap.add_argument('--v_stop', type=float, default=0.03, help='m/s: descent over when the lowest caster moves slower than this')
a = ap.parse_args()
f_in = f'{OUT}/{a.take}/table_traj.npz'
src = f'{OUT}/{a.take}/table_traj_pre_touchdown.npz'
if not os.path.exists(src): shutil.copy(f_in, src)
D = dict(np.load(src)); T = D['T_world_obj'].copy(); N = len(T); fps = float(D['fps'])
W = np.array([[sx * 0.316, sy * 0.239, 0.0] for sx in (-1, 1) for sy in (-1, 1)])
wz = (np.einsum('nij,kj->nki', T[:, :3, :3], W)[..., 2] + T[:, None, 2, 3]).min(1)
v = np.gradient(savgol_filter(wz, 9, 2)) * fps
td = a.touchdown
if td is None:   # anchor on the fastest point of the final descent (in the last 40% of the take), then search outward
    k0 = int(0.6 * N)
    kmin = k0 + int(np.argmin(v[k0:]))
    if v[kmin] > -a.v_stop:   # no clear final descent (e.g. the track barely moves): still end on the floor (user: every
        td = N - 1            # take ends with the table on the floor, the time is unknown), ramp over the last second
        ls = max(0, N - 1 - int(1.0 * fps)) if a.lower_start is None else a.lower_start
        print(f'WARNING {a.take}: no final descent faster than {a.v_stop} m/s found; resting imposed at the last frame -- check the video')
    else:
        i = kmin
        while i < N - 1 and v[i] <= -a.v_stop: i += 1
        td = i                                          # descent stops: touchdown
        i = kmin
        while i > 0 and v[i] <= -a.v_stop: i -= 1
        ls = i if a.lower_start is None else a.lower_start
else:
    ls = a.lower_start if a.lower_start is not None else max(0, td - int(1.0 * fps))
print(f'{a.take}: lower start {ls}, touchdown {td} of {N}; caster height there {wz[td]:.3f} m (bias removed)')
bias = wz[td]
eul = Rot.from_matrix(T[:, :3, :3]).as_euler('zyx')          # yaw, pitch, roll
yaw = np.unwrap(eul[:, 0])
for f in range(ls, N):
    s = 1.0 if f >= td else ((f - ls) / max(1, td - ls))
    s = s * s * (3 - 2 * s)
    R_lv = Rot.from_euler('zyx', [yaw[f], 0, 0])
    R_f = Rot.from_matrix(T[f, :3, :3])
    R_new = Slerp([0, 1], Rot.concatenate([R_f, R_lv]))(s).as_matrix()
    T[f, :3, :3] = R_new
    T[f, 2, 3] = (1 - s) * (T[f, 2, 3] - s * bias) + s * 0.0 if f >= td else T[f, 2, 3] - s * bias
# resting: the table doesn't move once it's down (the masks' base is still to <= 3 px on take_05; the track jitters 2-4 cm),
# so x / y / yaw are held at their median over the resting frames
xy_r = np.median(T[td:, :2, 3], 0); yaw_r = float(np.median(yaw[td:]))
for f in range(td, N):
    T[f, :3, :3] = Rot.from_euler('zyx', [yaw_r, 0, 0]).as_matrix()
    T[f, :2, 3] = xy_r
    T[f, 2, 3] = 0.0
wz2 = (np.einsum('nij,kj->nki', T[:, :3, :3], W)[..., 2] + T[:, None, 2, 3]).min(1)
D.update(T_world_obj=T, wheel_z=np.einsum('nij,kj->nki', T[:, :3, :3], W)[..., 2] + T[:, None, 2, 3], touchdown=td, lower_start=ls)
np.savez(f_in, **D)
print('casters (cm) every 6 from', max(0, ls - 12), ':', (wz2[max(0, ls - 12)::6] * 100).round(1))
