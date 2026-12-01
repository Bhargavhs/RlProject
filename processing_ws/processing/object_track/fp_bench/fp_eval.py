"""Benchmark box trajectories: held-out-view silhouette IoU, agreement with the 3-view track, smoothness.

Each entry: label=path[:cam_used...]. FoundationPose npz (T_cam_obj, cam) are converted to world.
Agreement with the reference (our 3-view refined track) is symmetry-aware (cuboid: 180 deg about x/y/z).
Usage: python fp_eval.py --ref <ref traj npz> --calib Y --box_masks D --actor_masks D --entry label=path:cams ...
"""
import argparse, os, sys, numpy as np
from scipy.spatial.transform import Rotation as Rot
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, os.path.join(HERE, '..', '..', 'id_repair'))
from track_box import Views, corners_local
from repair_mask_ids import load_calib

SYM = [np.eye(3)] + [Rot.from_euler(ax, 180, degrees=True).as_matrix() for ax in 'xyz']


def load_traj(path, cams):
    d = np.load(path, allow_pickle=True)
    if 'T_cam_obj' in d:
        c = str(d['cam']); cam = cams[c]; Twc = np.eye(4); Twc[:3, :3] = cam['R']; Twc[:3, 3] = cam['C']
        return np.einsum('ij,njk->nik', Twc, d['T_cam_obj'])
    return d['T_world_obj']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', required=True); ap.add_argument('--calib', required=True)
    ap.add_argument('--box_masks', required=True); ap.add_argument('--actor_masks', required=True)
    ap.add_argument('--entry', action='append', required=True)
    a = ap.parse_args()
    cams = load_calib(a.calib); names = sorted(cams)
    ref = np.load(a.ref, allow_pickle=True); Tr = ref['T_world_obj']; n = len(Tr); loc = corners_local(ref['dims'])
    views = Views(cams, a.box_masks, a.actor_masks, n)
    print(f'{"method":28s} {"cams used":18s} {"IoU used":>9s} {"IoU held-out":>12s} {"dpos med/p90 cm":>16s} {"drot med/p90 deg":>17s} {"acc p95 m/s2":>12s} {"lost%":>6s}')
    for e in a.entry:
        lab, rest = e.split('=', 1); path, *used = rest.split(':'); used = used[0].split(',') if used else names
        T = load_traj(path, cams)
        iou = np.stack([views.ious(f, loc @ T[f, :3, :3].T + T[f, :3, 3]) for f in range(n)])
        ui = [names.index(c) for c in used]; hi = [i for i in range(len(names)) if i not in ui]
        dp = np.linalg.norm(T[:, :3, 3] - Tr[:, :3, 3], axis=1)
        dr = np.array([min(np.linalg.norm(Rot.from_matrix((Tr[f, :3, :3] @ S).T @ T[f, :3, :3]).as_rotvec()) for S in SYM) for f in range(n)])
        acc = np.linalg.norm(np.diff(T[:, :3, 3], 2, axis=0), axis=1) * 900
        lost = np.mean(dp > 0.25) * 100
        hstr = f'{iou[:, hi].mean():.3f}' if hi else '   -'
        print(f'{lab:28s} {",".join(used):18s} {iou[:, ui].mean():9.3f} {hstr:>12s} {np.median(dp)*100:7.1f}/{np.percentile(dp, 90)*100:<7.1f}  '
              f'{np.degrees(np.median(dr)):7.1f}/{np.degrees(np.percentile(dr, 90)):<7.1f}  {np.percentile(acc, 95):10.1f} {lost:6.0f}')


if __name__ == '__main__':
    main()
