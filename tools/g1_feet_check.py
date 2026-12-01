"""Foot heights of a g1_pair.npz via MuJoCo FK (GMR's G1 model). Usage (GMR root): uv run python ../tools/g1_feet_check.py take_05"""
import os as _rlp_os  # portable paths: see paths.env.example
_RLP_ROOT = _rlp_os.environ.get('RLP_ROOT') or _rlp_os.path.normpath(_rlp_os.path.join(_rlp_os.path.dirname(_rlp_os.path.abspath(__file__)), '..'))
import sys, numpy as np, mujoco
from general_motion_retargeting.params import ROBOT_XML_DICT
m = mujoco.MjModel.from_xml_path(str(ROBOT_XML_DICT['unitree_g1'])); d = mujoco.MjData(m)
fl = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ('left_ankle_roll_link', 'right_ankle_roll_link')]
for t in sys.argv[1:]:
    p = np.load(f'{_RLP_ROOT}/data/robot_carry_gmr/{t}/g1_pair.npz')
    for n in ('C', 'H'):
        rp, rq, q = p[f'robot{n}_root_pos'], p[f'robot{n}_root_quat'], p[f'robot{n}_dof_pos']; z = []
        for i in range(len(rp)):
            d.qpos[:3] = rp[i]; d.qpos[3:7] = rq[i]; d.qpos[7:] = q[i]; mujoco.mj_kinematics(m, d)
            z.append([d.xpos[b][2] for b in fl])
        z = np.array(z); lo = z.min(1)
        print(f'{t} {n}: lower ankle z p5/p50/p95 {np.percentile(lo, [5, 50, 95]).round(3)} (G1 ankle-roll link sits ~0.03-0.04 m above the sole when flat)')
