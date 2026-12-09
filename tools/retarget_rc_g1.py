"""Retarget robot_carry_test takes (tools/rc_to_gmr.py output) to two Unitree G1s with GMR.
Run from the GMR repo root:  cd GMR && uv run python ../tools/retarget_rc_g1.py [take_01 ...]
Both people use the same human height, so GMR scales both roots (and their spacing) by the same factor about the world
origin; the x3 path is scaled the same way (xy * s, z * s: it rests at z=0, so it stays on the floor).
Each robot's root z is then offset so its lower sole's 10th percentile sits on z=0 (shared scale -> the shorter
person's G1 sank, the taller's floated).
Writes data/robot_carry_gmr/take_XX/g1_pair.npz (source fps ~23.76, quats wxyz):
  robot{C,H}_root_pos (T,3), robot{C,H}_root_quat (T,4), robot{C,H}_dof_pos (T,29), x3_pos_w, x3_quat_w, fps, root_scale,
  liftoff, setdown, grasp_onset (2,), release (2,)"""
import os as _rlp_os  # portable paths: see paths.env.example
_RLP_ROOT = _rlp_os.environ.get('RLP_ROOT') or _rlp_os.path.normpath(_rlp_os.path.join(_rlp_os.path.dirname(_rlp_os.path.abspath(__file__)), '..'))
import os, sys, pathlib, numpy as np, mujoco
from general_motion_retargeting.params import ROBOT_XML_DICT
_M = mujoco.MjModel.from_xml_path(str(ROBOT_XML_DICT['unitree_g1'])); _D = mujoco.MjData(_M)
_ANK = [mujoco.mj_name2id(_M, mujoco.mjtObj.mjOBJ_BODY, n) for n in ('left_ankle_roll_link', 'right_ankle_roll_link')]
ANKLE_ABOVE_SOLE = 0.035   # G1 ankle-roll body origin above the foot-sphere bottoms (flat foot)


def sole_z(rp, rq, q):
    z = []
    for i in range(len(rp)):
        _D.qpos[:3] = rp[i]; _D.qpos[3:7] = rq[i]; _D.qpos[7:] = q[i]; mujoco.mj_kinematics(_M, _D)
        z.append(min(_D.xpos[b][2] for b in _ANK) - ANKLE_ABOVE_SOLE)
    return np.array(z)
from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting.utils.smpl import get_smplx_data_offline_fast, load_smplx_file
SMPLX_FOLDER = pathlib.Path.cwd() / 'assets' / 'body_models'
D = os.environ.get('RC_GMR_DIR', f'{_RLP_ROOT}/data/robot_carry_gmr')
HEIGHT = float(os.environ.get('RC_HEIGHT', '1.63'))
SH_YAW_MAX = float(os.environ.get('RC_SH_YAW_MAX', '1.3'))
HIP_YAW_MAX = float(os.environ.get('RC_HIP_YAW_MAX', '0.7'))


def retarget(path):
    sd, bm, so, _ = load_smplx_file(path, SMPLX_FOLDER); fps = float(sd['mocap_frame_rate'])
    frames, afps = get_smplx_data_offline_fast(sd, bm, so, tgt_fps=fps); assert abs(afps - fps) < 1e-6
    g = GMR(actual_human_height=HEIGHT, src_human='smplx', tgt_robot='unitree_g1')
    # GMR's G1 caps the outward shoulder yaw at 2.0 rad; some arm poses of these takes sat on that cap in a twisted
    # branch (forearm rolled ~180 deg) that the tracker could not follow. Cap it at 1.3 so the IK takes the natural branch.
    import mink
    # Same for the hip yaw: C's crouches twisted the legs to -1.57 rad and snapped across (0.9 rad in one frame).
    for jn, lo, hi in (('left_shoulder_yaw_joint', -1.4, SH_YAW_MAX), ('right_shoulder_yaw_joint', -SH_YAW_MAX, 1.4),
                       ('left_hip_yaw_joint', -HIP_YAW_MAX, HIP_YAW_MAX), ('right_hip_yaw_joint', -HIP_YAW_MAX, HIP_YAW_MAX)):
        g.model.jnt_range[g.model.joint(jn).id] = (lo, hi)
    g.ik_limits[0] = mink.ConfigurationLimit(g.model)
    return np.stack([g.retarget(f) for f in frames]), fps, g.human_scale_table[g.human_root_name]


for t in sys.argv[1:] or [f'take_{i:02d}' for i in range(1, 13)]:
    o = f'{D}/{t}'; out = {}; sc = []
    for n in ('C', 'H'):
        q, fps, s = retarget(f'{o}/{n}.npz'); sc.append(s)
        out[f'robot{n}_root_pos'] = q[:, :3].astype(np.float32); out[f'robot{n}_root_quat'] = q[:, 3:7].astype(np.float32)
        out[f'robot{n}_dof_pos'] = q[:, 7:].astype(np.float32)
        sz = sole_z(q[:, :3], q[:, 3:7], q[:, 7:]); dz = -float(np.percentile(sz, 10))   # per-robot floor fix (z only)
        out[f'robot{n}_root_pos'][:, 2] += dz; out[f'robot{n}_floor_dz'] = np.array(dz)
        print(f'  {n}: lower sole p10 {-dz * 100:+.1f} cm -> shifted {dz * 100:+.1f} cm', flush=True)
    assert abs(sc[0] - sc[1]) < 1e-9; s = sc[0]
    out.update(fps=np.array(fps), root_scale=np.array(s))
    if os.path.exists(f'{o}/robot.npz'):   # x3 track (robot_carry_test only)
        r = np.load(f'{o}/robot.npz')
        out.update(x3_pos_w=(r['pos'] * s).astype(np.float32), x3_quat_w=r['quat_wxyz'].astype(np.float32),
                   **{k: r[k] for k in ('liftoff', 'setdown', 'grasp_onset', 'release', 'rest')})
    np.savez(f'{o}/g1_pair.npz', **out)
    print(f'{t}: {len(q)} frames, scale {s:.3f}, gap {np.linalg.norm(out["robotC_root_pos"][0] - out["robotH_root_pos"][0]):.2f} m, '
          f'pelvis z C {out["robotC_root_pos"][:, 2].mean():.2f} H {out["robotH_root_pos"][:, 2].mean():.2f}'
          + (f', x3 max z {out["x3_pos_w"][:, 2].max():.2f}' if 'x3_pos_w' in out else ''), flush=True)
