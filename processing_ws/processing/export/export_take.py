"""Export one take for retargeting: smoothed SMPL-X (both actors) + metric box trajectory, one npz.

World frame: Z-up, metres (mocap world rotated Y-up -> Z-up), refined 26-7-8 calibration. 30 fps.
Human smoothing: per-frame outlier rejection (Hampel on pelvis translation and per-joint rotations) followed by a
light Savitzky-Golay filter; joints/vertices are recomputed with the same SMPL-X model MaMMA used
(neutral, locked head, 16 betas). Box: refined multi-view track (already smoothed, floor-supported at rest).

Usage: python export_take.py <take_XX> [--tag v2] [--out_dir D] [--no_smooth]
Output keys:
  fps, world, actor_names
  smplx_pose (2,N,165) axis-angle [global 3 | body 63 | jaw 3 | leye 3 | reye 3 | lhand 45 | rhand 45]
  smplx_betas (2,16), smplx_transl (2,N,3), joints (2,N,127,3)   [SMPL-X locked-head neutral, flat_hand_mean=False]
  box_pos (N,3), box_quat_wxyz (N,4), box_half_extents (3,), box_mass_kg, box_rest (N,) bool
"""
import os as _rlp_os  # portable paths: see paths.env.example
_RLP_ROOT = _rlp_os.environ.get('RLP_ROOT') or _rlp_os.path.normpath(_rlp_os.path.join(_rlp_os.path.dirname(_rlp_os.path.abspath(__file__)), '../../..'))
import argparse, json, os, sys, numpy as np, torch
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation as Rot

M = f'{_RLP_ROOT}/mamma'
P = f'{_RLP_ROOT}/processing_ws/processing'
DS = 'multiagent_26_7_8'
sys.path.insert(0, f'{M}/optimization')
from utils_smplx import get_smplx_models, get_smplx_forward


def hampel(x, w=3, k=3.0):
    """Replace samples further than k*MAD from the rolling median (per column) by the rolling median."""
    x = x.copy(); n = len(x)
    for i in range(n):
        lo, hi = max(0, i - w), min(n, i + w + 1); med = np.median(x[lo:hi], 0)
        mad = 1.4826 * np.median(np.abs(x[lo:hi] - med), 0) + 1e-6
        bad = np.abs(x[i] - med) > k * mad
        x[i, bad] = med[bad]
    return x


def smooth_translation(t):
    t = hampel(t, 3, 3.0)
    return savgol_filter(t, 7, 2, axis=0)


def smooth_rotations(aa):
    """aa: (N, J*3) axis-angle. Per joint: quaternions, hemisphere-aligned, Hampel + Savitzky-Golay, renormalise."""
    N = aa.shape[0]; J = aa.shape[1] // 3; out = np.zeros_like(aa)
    for j in range(J):
        q = Rot.from_rotvec(aa[:, 3 * j:3 * j + 3]).as_quat()
        for i in range(1, N):
            if q[i] @ q[i - 1] < 0: q[i] = -q[i]
        q = savgol_filter(hampel(q, 3, 3.0), 7, 2, axis=0); q /= np.linalg.norm(q, axis=1, keepdims=True)
        out[:, 3 * j:3 * j + 3] = Rot.from_quat(q).as_rotvec()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('take'); ap.add_argument('--tag', default='v2'); ap.add_argument('--out_dir', default=f'{P}/export/26-7-8')
    ap.add_argument('--no_smooth', action='store_true')
    a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
    d3 = f'{M}/output/ma_3d/{a.tag}/{DS}/{a.take}'
    prm = [np.load(f'{d3}/smplx_params_body_id-0{b}.npz', allow_pickle=True) for b in (0, 1)]
    ref = [np.load(f'{d3}/verts_joints_body_id-0{b}.npz')['pred_joints'] for b in (0, 1)]
    N = prm[0]['smplx_pose'].shape[0]
    models = get_smplx_models(f'{M}/data/body_models/smplx_locked_head', 16, n_people=1, device='cuda')[0]
    poses, transl, betas, joints = [], [], [], []
    for b in (0, 1):
        pose = prm[b]['smplx_pose'].astype(np.float64); tr = prm[b]['smplx_translation'].astype(np.float64); be = prm[b]['smplx_betas'][0]
        with torch.no_grad():
            o = get_smplx_forward(torch.tensor(pose, dtype=torch.float32, device='cuda'), torch.tensor(np.tile(be, (N, 1)), dtype=torch.float32, device='cuda'),
                                  torch.tensor(tr, dtype=torch.float32, device='cuda'), 'neutral', models)
        err = np.abs(o.joints.cpu().numpy() - ref[b]).max()
        assert err < 1e-3, f'SMPL-X reconstruction mismatch ({err:.4f} m): model settings differ from MaMMA'
        if not a.no_smooth:
            pose = smooth_rotations(pose); tr = smooth_translation(tr)
        with torch.no_grad():
            o = get_smplx_forward(torch.tensor(pose, dtype=torch.float32, device='cuda'), torch.tensor(np.tile(be, (N, 1)), dtype=torch.float32, device='cuda'),
                                  torch.tensor(tr, dtype=torch.float32, device='cuda'), 'neutral', models)
        J = o.joints.cpu().numpy()
        jr = np.linalg.norm(np.diff(ref[b][:, 0], axis=0), axis=1); js = np.linalg.norm(np.diff(J[:, 0], axis=0), axis=1)
        print(f'actor {b}: recon err {err * 1000:.2f} mm | pelvis jump max {jr.max() * 100:.1f} -> {js.max() * 100:.1f} cm, '
              f'p99 {np.percentile(jr, 99) * 100:.1f} -> {np.percentile(js, 99) * 100:.1f} cm | mean joint shift {np.linalg.norm(J - ref[b], axis=-1).mean() * 100:.1f} cm')
        poses.append(pose.astype(np.float32)); transl.append(tr.astype(np.float32)); betas.append(be.astype(np.float32)); joints.append(J.astype(np.float32))
    bx = np.load(f'{P}/object_track/{a.take}/box_traj_refined.npz', allow_pickle=True); spec = json.load(open(f'{P}/object_mesh/box_26-7-8/box_spec.json'))
    assert len(bx['pos']) == N, (len(bx['pos']), N)
    out = f'{a.out_dir}/{a.take}.npz'
    np.savez(out, fps=30, world='Z-up metres, mocap world (Y-up->Z-up), refined 26-7-8 calib',
             actor_names=np.array(['actor0_taller', 'actor1_shorter']),
             smplx_pose=np.stack(poses), smplx_betas=np.stack(betas), smplx_transl=np.stack(transl), joints=np.stack(joints),
             smplx_model='SMPL-X locked-head neutral, 16 betas, flat_hand_mean=False, use_pca=False',
             box_pos=bx['pos'].astype(np.float32), box_quat_wxyz=bx['quat_wxyz'].astype(np.float32),
             box_half_extents=np.array(spec['half_extents_m'], np.float32), box_mass_kg=spec['mass_kg'],
             box_rest=bx['rest'] if 'rest' in bx else np.zeros(N, bool), smoothed=not a.no_smooth)
    print('wrote', out)


if __name__ == '__main__':
    main()
