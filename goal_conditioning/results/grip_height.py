"""Grip height along the bottle axis: the holding hand's palm point (strict_inhand_insp's) projected on the bottle axis,
relative to the bottle centre (cm, + = toward the cap), sim recording vs reference, per robot over its hold frames.
  SM_HAND=inspire python results/grip_height.py <ref_dir> <take> <record_prefix> [...]"""
import sys, numpy as np, mujoco
sys.path.insert(0, '/workspace/supermimic')
from supermimic.robot import G1_JOINT_NAMES, HAND_JOINT_NAMES, HAND_ACT_NAMES, HAND_MIMIC
m = mujoco.MjModel.from_xml_path('/workspace/supermimic/data/g1_description/g1_29dof_inspire.xml'); d = mujoco.MjData(m)
QG = np.array([m.jnt_qposadr[m.joint(n).id] for n in G1_JOINT_NAMES])
HB = [m.body('L_hand_base_link').id, m.body('R_hand_base_link').id]; GR = np.array([-0.027, -0.09, 0.0])
def palm_z(rp, rq, q29, h, bp, bq):
  d.qpos[:] = 0; d.qpos[:3] = rp; d.qpos[3:7] = rq; d.qpos[QG] = q29; mujoco.mj_kinematics(m, d)
  p = d.xpos[HB[h]] + d.xmat[HB[h]].reshape(3, 3) @ GR
  R = np.zeros(9); mujoco.mju_quat2Mat(R, bq); return float((p - bp) @ R.reshape(3, 3)[:, 2])
ref_dir, take = sys.argv[1], sys.argv[2]
REF = [np.load(f'{ref_dir}/a{a}/{take}.npz') for a in (0, 1)]
for pre in sys.argv[3:]:
  A = [np.load(f'{pre}_a{k}.npz', allow_pickle=True) for k in (0, 1)]
  f = A[0]['f'][:, 0].astype(int); al = A[0]['alive'][:, 0].astype(bool)
  out = []
  for a, who in ((0, 'giver'), (1, 'receiver')):
    W = REF[a]['hand_weight']; zs, zr = [], []
    for k in np.flatnonzero(al):
      if W[f[k]].max() < 0.9: continue
      h = int(np.argmax(W[f[k]])); r = REF[a]
      zs.append(palm_z(A[a]['root_p'][k, 0], A[a]['root_quat'][k, 0], A[a]['q'][k, 0][:29], h, A[0]['box_p'][k, 0], A[0]['box_quat'][k, 0]))
      zr.append(palm_z(r['body_pos_w'][f[k], 0], r['body_quat_w'][f[k], 0], r['joint_pos'][f[k]], h, r['box_pos_w'][f[k]], r['box_quat_w'][f[k]]))
    zs, zr = np.array(zs) * 100, np.array(zr) * 100
    out.append(f'{who}: sim {zs.mean():+5.1f} ref {zr.mean():+5.1f} cm (|diff| mean {np.abs(zs - zr).mean():4.1f}, frames {len(zs)})' if len(zs) else f'{who}: no hold frames')
  print(pre.split('/')[-1], '|', ' | '.join(out))
