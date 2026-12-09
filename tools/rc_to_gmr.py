"""robot_carry_test export (processing_rl/export/robot_carry_test/take_XX.npz) -> GMR input.
Writes data/robot_carry_gmr/take_XX/{C,H}.npz (AMASS-style SMPL-X: pose_body, root_orient, trans, betas[16], gender,
mocap_frame_rate; Z-up world, floor z=0, same SMPL-X locked-head neutral model) and robot.npz (x3 pose + events).
Usage: python tools/rc_to_gmr.py [take_01 ...]"""
import os as _rlp_os  # portable paths: see paths.env.example
import os, sys, numpy as np
_RLP_ROOT = _rlp_os.environ.get('RLP_ROOT') or _rlp_os.path.normpath(_rlp_os.path.join(_rlp_os.path.dirname(_rlp_os.path.abspath(__file__)), '..'))
# RC_EXPORT / RC_GMR_DIR pick another session (e.g. new_hand_over_test, which has no x3 track)
EXP = os.environ.get('RC_EXPORT', f'{_RLP_ROOT}/processing_ws/processing_rl/export/robot_carry_test')
OUT = os.environ.get('RC_GMR_DIR', f'{_RLP_ROOT}/data/robot_carry_gmr')
takes = sys.argv[1:] or [f'take_{i:02d}' for i in range(1, 13)]
for t in takes:
    d = np.load(f'{EXP}/{t}.npz', allow_pickle=True); o = f'{OUT}/{t}'; os.makedirs(o, exist_ok=True)
    fps = float(d['fps'])
    for a, name in enumerate(d['actor_names']):
        p = d['smplx_pose'][a]
        np.savez(f'{o}/{name}.npz', pose_body=p[:, 3:66].astype(np.float32), root_orient=p[:, :3].astype(np.float32),
                 trans=d['smplx_transl'][a].astype(np.float32), betas=d['smplx_betas'][a].astype(np.float32),
                 gender=np.array('neutral'), mocap_frame_rate=np.array(fps))
    if 'robot_pos' in d: np.savez(f'{o}/robot.npz', pos=d['robot_pos'], quat_wxyz=d['robot_quat_wxyz'], rest=d['robot_rest'],
             liftoff=d['robot_liftoff'], setdown=d['robot_setdown'], grasp_onset=d['robot_grasp_onset'],
             release=d['robot_release'], contact=d['robot_contact'], fps=np.array(fps), actor_names=d['actor_names'])
    print(t, d['actor_names'], d['smplx_pose'].shape, f'{fps:.3f} fps')
