"""g1_pair.npz (tools/retarget_rc_g1.py) -> mjlab/SuperMimic motion npz, one per robot, 50 fps, no wandb upload.
Uses mjlab's csv_to_npz MotionLoader (interpolation + finite-difference velocities). Run in the supermimic env:
  cd supermimic && uv run python ../tools/g1pair_to_motion.py [take_01 ...]
Out: data/robot_carry_motions/take_XX_{C,H}.npz (root_pos_w, root_quat_w wxyz, root_lin/ang_vel_w, joint_pos/vel,
joint_names, fps) + take_XX_x3.npz (x3 pose resampled to 50 fps, events as 50 fps frame indices)."""
import os as _rlp_os  # portable paths: see paths.env.example
_RLP_ROOT = _rlp_os.environ.get('RLP_ROOT') or _rlp_os.path.normpath(_rlp_os.path.join(_rlp_os.path.dirname(_rlp_os.path.abspath(__file__)), '..'))
import os, sys, tempfile, numpy as np, torch
from mjlab.scripts import csv_to_npz as c2n
import inspect
SRC = inspect.getsource(c2n.main); JOINTS = [l.strip().strip('",') for l in SRC.split('joint_names=[')[1].split(']')[0].splitlines() if l.strip()]
assert len(JOINTS) == 29, JOINTS
D = os.environ.get('RC_GMR_DIR', f'{_RLP_ROOT}/data/robot_carry_gmr'); O = os.environ.get('RC_MOTION_DIR', f'{_RLP_ROOT}/data/robot_carry_motions')
os.makedirs(O, exist_ok=True)
OUT_FPS = 50.0
for t in sys.argv[1:] or [f'take_{i:02d}' for i in range(1, 13)]:
    p = np.load(f'{D}/{t}/g1_pair.npz'); fps = float(p['fps'])
    for n in ('C', 'H'):
        q = p[f'robot{n}_root_quat']   # wxyz -> csv wants xyzw
        rows = np.c_[p[f'robot{n}_root_pos'], q[:, 1:], q[:, :1], p[f'robot{n}_dof_pos']]
        with tempfile.NamedTemporaryFile('w', suffix='.csv', delete=False) as f: np.savetxt(f, rows, delimiter=','); path = f.name
        m = c2n.MotionLoader(motion_file=path, joint_names=JOINTS, input_fps=fps, output_fps=OUT_FPS, device='cpu'); os.unlink(path)
        np.savez(f'{O}/{t}_{n}.npz', fps=[OUT_FPS], joint_names=JOINTS, joint_pos=m.motion_dof_poss.numpy(), joint_vel=m.motion_dof_vels.numpy(),
                 root_pos_w=m.motion_base_poss.numpy(), root_quat_w=m.motion_base_rots.numpy(),
                 root_lin_vel_w=m.motion_base_lin_vels.numpy(), root_ang_vel_w=m.motion_base_ang_vels.numpy())
        T = m.output_frames
    if 'x3_pos_w' not in p: print(f'{t}: {T} frames @ {OUT_FPS:.0f} fps ({T / OUT_FPS:.1f} s), no x3 track'); continue
    tt = np.arange(T) / OUT_FPS; ts = np.arange(len(p['x3_pos_w'])) / fps
    pos = np.stack([np.interp(tt, ts, p['x3_pos_w'][:, k]) for k in range(3)], 1)
    from scipy.spatial.transform import Rotation as R, Slerp
    qx = p['x3_quat_w']; rot = Slerp(ts, R.from_quat(qx[:, [1, 2, 3, 0]]))(np.clip(tt, 0, ts[-1])).as_quat()[:, [3, 0, 1, 2]]
    cv = lambda f: np.round(np.asarray(f) / fps * OUT_FPS).astype(int)
    np.savez(f'{O}/{t}_x3.npz', pos_w=pos.astype(np.float32), quat_w=rot.astype(np.float32), fps=OUT_FPS, root_scale=p['root_scale'],
             liftoff=cv(p['liftoff']), setdown=cv(p['setdown']), grasp_onset=cv(p['grasp_onset']), release=cv(p['release']),
             actor_order=np.array(['C', 'H']))
    print(f'{t}: {T} frames @ {OUT_FPS:.0f} fps ({T / OUT_FPS:.1f} s); grasp {cv(p["grasp_onset"])} lift {cv(p["liftoff"])} set {cv(p["setdown"])} release {cv(p["release"])}')
