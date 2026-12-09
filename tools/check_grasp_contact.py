"""Palm-to-bottle-surface distance of the retargeted G1s while a hand holds the bottle.
Run from GMR:  uv run python ../tools/check_grasp_contact.py <g1_pair.npz> <bottle_traj.npz>"""
import sys, numpy as np, mujoco
from general_motion_retargeting.params import ROBOT_XML_DICT
M = mujoco.MjModel.from_xml_path(str(ROBOT_XML_DICT['unitree_g1'])); D = mujoco.MjData(M)
g = np.load(sys.argv[1]); B = np.load(sys.argv[2]); s = float(g['root_scale'])
for a, n in enumerate(B['actor_names']):
    d = []; fr = []
    for f in range(len(B['holder'])):
        h = B['holder_hand'][f, a]
        if h < 0: continue
        D.qpos[:3] = g[f'robot{n}_root_pos'][f]; D.qpos[3:7] = g[f'robot{n}_root_quat'][f]; D.qpos[7:] = g[f'robot{n}_dof_pos'][f]
        mujoco.mj_kinematics(M, D); b = M.body(('left', 'right')[h] + '_rubber_hand').id
        p = D.xpos[b] + D.xmat[b].reshape(3, 3) @ [0.045, 0, 0]; c = B['centre'][f] * s; ax = B['axis'][f]; v = p - c
        d.append(np.linalg.norm(v - (v @ ax) * ax) - 0.036); fr.append(f)
    d = np.array(d) * 100
    print(f'{n}: {len(d)} held frames, palm-to-surface median {np.median(d):.1f} cm, p90 {np.percentile(d, 90):.1f} cm, '
          f'worst frames {[fr[i] for i in np.argsort(-d)[:5]]}')
