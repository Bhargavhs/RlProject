"""Pre-roll for takes whose giver grabs the object within the first few frames (2026-12-08: takes 08 / 10 / 11 grab at frames
15-23, so with a moved start the hand sweeps into the bottle and knocks it over). Prepends N frames in which both robots
stand in their first frame and the giver's (a0) arms move smoothly from a retracted pose (the --like take's a0 first-frame
arm joints) into the take's own first frame; the object rests. All other takes are copied unchanged.
  python tools/preroll_takes.py <src_ref_dir> <dst_ref_dir> --takes take_08 take_10 take_11 [--n 50] [--like take_06]"""
import argparse, glob, os, shutil, sys, numpy as np, mujoco
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from supermimic.robot import G1_JOINT_NAMES
ap = argparse.ArgumentParser(); ap.add_argument('src'); ap.add_argument('dst'); ap.add_argument('--takes', nargs='+'); ap.add_argument('--n', type=int, default=50)
ap.add_argument('--like', default='take_06'); ap.add_argument('--down', action='store_true', help='retracted pose: arms hanging (zero arm joints, elbows slightly bent)'); a = ap.parse_args()
ARM = [i for i, n in enumerate(G1_JOINT_NAMES) if any(k in n for k in ('shoulder', 'elbow', 'wrist'))]
m = mujoco.MjModel.from_xml_path(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data/g1_description/g1_29dof_inspire.xml')); d = mujoco.MjData(m)
QA = np.array([m.jnt_qposadr[m.joint(n).id] for n in G1_JOINT_NAMES]); WR = [m.body('left_wrist_yaw_link').id, m.body('right_wrist_yaw_link').id]
def wrist_gap(r, f, q):  # closest giver wrist to the object axis (xy), cm
  d.qpos[:] = 0; d.qpos[:3] = r['body_pos_w'][f, 0]; d.qpos[3:7] = r['body_quat_w'][f, 0]; d.qpos[QA] = q; mujoco.mj_kinematics(m, d)
  return min(np.linalg.norm(d.xpos[w][:2] - r['box_pos_w'][f][:2]) for w in WR) * 100
for k in ('a0', 'a1'):
  os.makedirs(f'{a.dst}/{k}', exist_ok=True)
  for f in glob.glob(f'{a.src}/{k}/*.npz'): shutil.copy(f, f'{a.dst}/{k}/')
qlike = np.load(f'{a.src}/a0/{a.like}.npz')['joint_pos'][0].copy()
if a.down:
  qlike[ARM] = 0.0
  for i, n in enumerate(G1_JOINT_NAMES):
    if 'elbow' in n: qlike[i] = 0.3
r6 = dict(np.load(f'{a.src}/a0/{a.like}.npz', allow_pickle=True)); print(f'{a.like}: giver wrist starts {wrist_gap(r6, 0, r6["joint_pos"][0]):.1f} cm from the object axis')
s = np.linspace(0, 1, a.n, endpoint=False); s = s * s * (3 - 2 * s)
for t in a.takes:
  for k in ('a0', 'a1'):
    r = dict(np.load(f'{a.src}/{k}/{t}.npz', allow_pickle=True)); T = len(r['joint_pos']); o = dict(r)
    for key, v in r.items():
      if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == T: o[key] = np.concatenate([np.repeat(v[:1], a.n, 0), v], 0)
    if k == 'a0':
      q0 = r['joint_pos'][0]; pre = np.repeat(q0[None], a.n, 0); pre[:, ARM] = qlike[ARM][None] * (1 - s[:, None]) + q0[ARM][None] * s[:, None]
      o['joint_pos'][:a.n] = pre.astype(r['joint_pos'].dtype)
      print(f'{t}: giver wrist starts {wrist_gap(r, 0, q0):.1f} cm from the object axis; with the pre-roll {wrist_gap(r, 0, pre[0]):.1f} cm; '
            f'grasp frame {int(r["grasp_frame"])} -> {int(r["grasp_frame"]) + a.n}, T {T} -> {T + a.n}')
    o['grasp_frame'] = np.array(int(r['grasp_frame']) + a.n)
    np.savez(f'{a.dst}/{k}/{t}.npz', **o)
