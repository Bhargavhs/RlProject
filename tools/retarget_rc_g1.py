"""Retarget robot_carry_test takes (tools/rc_to_gmr.py output) to two Unitree G1s with GMR.
Run from the GMR repo root:  cd GMR && uv run python ../tools/retarget_rc_g1.py [take_01 ...]
Per-person height (RC_PER_PERSON=1, default): each person's height is measured from their SMPL-X betas (T-pose vertex
extent) and given to GMR, so limbs scale per person; their root xy is then rescaled to the common scale (mean of both),
so the spacing between them and the object paths stay consistent. RC_PER_PERSON=0: one shared RC_HEIGHT (old behaviour).
GMR scales roots about the world origin; the x3 / bottle paths are scaled the same way (* common scale).
Grasp contact (RC_BOTTLE_DIR/take_XX/bottle_traj.npz, if present): while a hand holds the bottle (holder_hand), that
G1 arm's 7 joints (and, less, the 3 waist joints) are moved by damped least-squares IK so the palm sits on the bottle surface (radius + PALM_GAP from
the axis, within the bottle's length), ramped in/out over RAMP frames; corrections over MAX_FIX are skipped.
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
PER_PERSON = os.environ.get('RC_PER_PERSON', '1') == '1'
BOT = os.environ.get('RC_BOTTLE_DIR') or (f"{_RLP_ROOT}/processing_ws/processing_rl/object_track/{os.environ['RL_SESSION']}"
                                         if os.environ.get('RL_SESSION') else '')   # bottle tracks of that session
B_RADIUS, B_HALF = 0.036, 0.125          # olive bottle (bt_common)
PALM_GAP, RAMP, MAX_FIX = 0.015, 8, 0.20
ARM = {s_: [f'{s_}_{j}_joint' for j in ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll',
                                          'wrist_pitch', 'wrist_yaw')] for s_ in ('left', 'right')}
WAIST = ['waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint']   # also bent when the arm alone cannot reach
_HAND = {s_: mujoco.mj_name2id(_M, mujoco.mjtObj.mjOBJ_BODY, f'{s_}_rubber_hand') for s_ in ('left', 'right')}
PALM_OFF = np.array([0.045, 0.0, 0.0])   # palm centre in the rubber-hand frame (approx.)


def human_height(path):
    """standing height of this person's SMPL-X body (betas, zero pose)"""
    import torch
    sd, bm, so, _ = load_smplx_file(path, SMPLX_FOLDER)
    b = torch.as_tensor(np.load(path)['betas'][None, :bm.num_betas], dtype=torch.float32)
    v = bm(betas=b, return_verts=True).vertices[0].detach().numpy()
    return float(v[:, 1].max() - v[:, 1].min())


def palm(q, side):
    _D.qpos[:] = q; mujoco.mj_kinematics(_M, _D); mujoco.mj_comPos(_M, _D)
    return _D.xpos[_HAND[side]] + _D.xmat[_HAND[side]].reshape(3, 3) @ PALM_OFF


def contact_fix(q, centre, axis, hand_idx):
    """q (T,36) one robot; centre/axis (T,3) bottle (robot scale); hand_idx (T,) -1/0 left/1 right -> corrected q, stats"""
    q = q.copy(); T = len(q); stats = []
    for hi, side in enumerate(('left', 'right')):
        on = hand_idx == hi
        if not on.any(): continue
        # ramp weight: 1 inside holds, linear over RAMP frames outside them
        dist = np.full(T, 1e9); idx = np.where(on)[0]
        for f in range(T): dist[f] = np.abs(idx - f).min()
        w = np.clip(1 - dist / RAMP, 0, 1)
        js = ARM[side] + WAIST
        dof = np.array([_M.jnt_dofadr[_M.joint(j).id] for j in js]); qa = np.array([_M.jnt_qposadr[_M.joint(j).id] for j in js])
        lo, hi_ = _M.jnt_range[[_M.joint(j).id for j in js]].T
        reg = np.r_[np.full(7, 1.0), np.full(3, 4.0)]   # waist moves less than the arm
        for f in np.where(w > 0)[0]:
            p = palm(q[f], side); a = axis[f] / np.linalg.norm(axis[f]); v = p - centre[f]
            t = np.clip(v @ a, -B_HALF + 0.02, B_HALF - 0.02); r = v - (v @ a) * a; rn = np.linalg.norm(r)
            if rn < 1e-6: continue
            tgt = centre[f] + t * a + r / rn * (B_RADIUS + PALM_GAP)
            goal = p + w[f] * (tgt - p)
            if np.linalg.norm(tgt - p) > MAX_FIX: stats.append(np.nan); continue
            x = q[f].copy()
            for _ in range(60):
                e = goal - palm(x, side)
                if np.linalg.norm(e) < 2e-3: break
                jp = np.zeros((3, _M.nv)); mujoco.mj_jac(_M, _D, jp, None, _D.xpos[_HAND[side]] + _D.xmat[_HAND[side]].reshape(3, 3) @ PALM_OFF, _HAND[side])
                J = jp[:, dof] / reg; dq = (J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(3), e)) / reg
                x[qa] = np.clip(x[qa] + dq, lo, hi_)
            if on[f]: stats.append(np.linalg.norm(goal - p))
            q[f] = x
    return q, stats
SH_YAW_MAX = float(os.environ.get('RC_SH_YAW_MAX', '1.3'))
HIP_YAW_MAX = float(os.environ.get('RC_HIP_YAW_MAX', '0.7'))


def retarget(path, height):
    sd, bm, so, _ = load_smplx_file(path, SMPLX_FOLDER); fps = float(sd['mocap_frame_rate'])
    frames, afps = get_smplx_data_offline_fast(sd, bm, so, tgt_fps=fps); assert abs(afps - fps) < 1e-6
    g = GMR(actual_human_height=height, src_human='smplx', tgt_robot='unitree_g1')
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
    o = f'{D}/{t}'; out = {}; sc = []; qs = {}
    hts = {n: human_height(f'{o}/{n}.npz') if PER_PERSON else HEIGHT for n in ('C', 'H')}
    for n in ('C', 'H'):
        q, fps, s_ = retarget(f'{o}/{n}.npz', hts[n]); sc.append(s_); qs[n] = q
    s = float(np.mean(sc))   # common scale for spacing and object paths
    bt = f'{BOT}/{t}/bottle_traj.npz' if BOT else ''
    B = np.load(bt) if bt and os.path.exists(bt) else None
    for k, n in enumerate(('C', 'H')):
        q = qs[n].copy(); q[:, :2] *= s / sc[k]      # root xy back on the common scale
        sz = sole_z(q[:, :3], q[:, 3:7], q[:, 7:]); dz = -float(np.percentile(sz, 10))   # per-robot floor fix (z only),
        q[:, 2] += dz; out[f'robot{n}_floor_dz'] = np.array(dz)                           # before the contact fix
        print(f'  {n}: lower sole p10 {-dz * 100:+.1f} cm -> shifted {dz * 100:+.1f} cm', flush=True)
        if B is not None:
            assert len(B['centre']) == len(q), (len(B['centre']), len(q))
            ai = list(B['actor_names']).index(n)
            q, st = contact_fix(q, B['centre'] * s, B['axis'], B['holder_hand'][:, ai])
            st = np.array(st, float)
            print(f'  {n}: contact fix on {np.isfinite(st).sum()} held frames, mean move {np.nanmean(st) * 100 if np.isfinite(st).any() else 0:.1f} cm,'
                  f' {np.isnan(st).sum()} skipped (> {MAX_FIX * 100:.0f} cm)', flush=True)
        out[f'robot{n}_height'] = np.array(hts[n]); out[f'robot{n}_scale'] = np.array(sc[k])
        out[f'robot{n}_root_pos'] = q[:, :3].astype(np.float32); out[f'robot{n}_root_quat'] = q[:, 3:7].astype(np.float32)
        out[f'robot{n}_dof_pos'] = q[:, 7:].astype(np.float32)
    out.update(fps=np.array(fps), root_scale=np.array(s))
    if B is not None:
        out.update(bottle_pos_w=(B['pos'] * s).astype(np.float32), bottle_quat_w=B['quat_wxyz'].astype(np.float32),
                   bottle_holder=B['holder'], bottle_holder_hand=B['holder_hand'])
    if os.path.exists(f'{o}/robot.npz'):   # x3 track (robot_carry_test only)
        r = np.load(f'{o}/robot.npz')
        out.update(x3_pos_w=(r['pos'] * s).astype(np.float32), x3_quat_w=r['quat_wxyz'].astype(np.float32),
                   **{k: r[k] for k in ('liftoff', 'setdown', 'grasp_onset', 'release', 'rest')})
    np.savez(f'{o}/g1_pair.npz', **out)
    print(f'{t}: {len(q)} frames, heights C {hts["C"]:.2f} H {hts["H"]:.2f} m, scale C {sc[0]:.3f} H {sc[1]:.3f} (common {s:.3f}), gap {np.linalg.norm(out["robotC_root_pos"][0] - out["robotH_root_pos"][0]):.2f} m, '
          f'pelvis z C {out["robotC_root_pos"][:, 2].mean():.2f} H {out["robotH_root_pos"][:, 2].mean():.2f}'
          + (f', x3 max z {out["x3_pos_w"][:, 2].max():.2f}' if 'x3_pos_w' in out else ''), flush=True)
