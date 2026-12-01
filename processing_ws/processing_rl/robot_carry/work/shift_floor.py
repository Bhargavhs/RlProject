"""Lift an exported RL take so the people's lowest soles sit on z=0 (constant floor offset; tilt already fixed).
Usage: python shift_floor.py <export npz> [--dz <m>]   (default: dz = -mean over actors of the p20 lowest-sole z)
Writes in place: smplx_transl[...,2] += dz, joints[...,2] += dz, and records floor_shift_m."""
import sys, numpy as np
f = sys.argv[1]; d = dict(np.load(f, allow_pickle=True))
if 'floor_shift_m' in d: sys.exit(f'{f}: already shifted by {float(d["floor_shift_m"]):+.3f} m')
J = d['joints']; SOLE = np.array([60, 62, 63, 65])
low = [np.percentile(J[a][np.arange(J.shape[1]), SOLE[np.argmin(J[a][:, SOLE, 2], -1)]][:, 2], 20) for a in range(len(J))]
dz = float(sys.argv[3]) if '--dz' in sys.argv else -float(np.mean(low))
d['smplx_transl'][..., 2] += dz; d['joints'][..., 2] += dz; d['floor_shift_m'] = np.float64(dz)
np.savez(f, **d); print(f'{f}: soles p20 {np.round(np.array(low)*100,1)} cm -> shifted {dz*100:+.1f} cm')
