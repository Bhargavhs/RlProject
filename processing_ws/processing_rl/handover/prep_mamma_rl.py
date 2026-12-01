"""Prepare an RL_Project (hand_over_test-format) session for MaMMA.

- Calib YAML (MaMMA schema: T_world_cam, quat [w,x,y,z], OpenCV camera, pinhole on the
  undistorted videos). extrinsics.json gives T_ref_cam in the cam_1 frame (OpenCV axes, metres).
  World = T_world_ref @ T_ref_cam, where T_world_ref comes from --world (floor fit, Z-up, floor z=0)
  or, if absent, a provisional guess (up = mean of the cameras' -y axes, origin = point closest to
  all optical axes, dropped 1.0 m below the mean camera height) used only to get a first ma_2d.
- Symlinks <undist>/take_XX/cam_{1,2,3}.mp4 into <mamma>/data/<dataset>/take_XX/videos/.
- Capture JSON listing all takes.
Usage: python prep_mamma_rl.py <raw session dir> <undistorted dir> <dataset> [--world T_world_ref.npy] [--tag suffix]
"""
import os as _rlp_os  # portable paths: see paths.env.example
_RLP_ROOT = _rlp_os.environ.get('RLP_ROOT') or _rlp_os.path.normpath(_rlp_os.path.join(_rlp_os.path.dirname(_rlp_os.path.abspath(__file__)), '../../..'))
import argparse, json, os
from pathlib import Path
import numpy as np, yaml
from scipy.spatial.transform import Rotation as Rot

ap = argparse.ArgumentParser()
ap.add_argument('raw'); ap.add_argument('undist'); ap.add_argument('dataset')
ap.add_argument('--world', default=None); ap.add_argument('--tag', default='')
a = ap.parse_args()
raw, und = Path(a.raw).resolve(), Path(a.undist).resolve()
M = Path(f'{_RLP_ROOT}/mamma')
EXO = ['cam_1', 'cam_2', 'cam_3']
ext = json.load(open(raw / 'extrinsics.json'))
T_ref = {c: np.array(ext['cameras'][c]['T_ref_cam']) for c in EXO}

if a.world:
    W = np.load(a.world); src = a.world
else:
    up = -np.mean([T_ref[c][:3, 1] for c in EXO], 0); up /= np.linalg.norm(up)
    A = np.zeros((3, 3)); b = np.zeros(3)
    for c in EXO:
        d = T_ref[c][:3, 2]; P = np.eye(3) - np.outer(d, d); A += P; b += P @ T_ref[c][:3, 3]
    ctr = np.linalg.solve(A, b)
    h = np.mean([T_ref[c][:3, 3] @ up for c in EXO]) - 1.0
    ctr = ctr - (ctr @ up - h) * up
    x = T_ref['cam_1'][:3, 2] - (T_ref['cam_1'][:3, 2] @ up) * up; x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(up, x), up])  # rows: world axes in ref coords
    W = np.eye(4); W[:3, :3] = R; W[:3, 3] = -R @ ctr; src = 'provisional (camera -y mean up, cams ~1 m above floor)'

cams = {}
for c in EXO:
    T = W @ T_ref[c]
    x, y, z, w = Rot.from_matrix(T[:3, :3]).as_quat()
    K = np.array(json.load(open(und / f'intrinsics_{c}.json'))['K'])
    cams[c] = dict(camera_model='pinhole', distortion_model='radtan',
                   intrinsics=[float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])],
                   distortion_coeffs=[0.0] * 4, resolution=json.load(open(und / f'intrinsics_{c}.json'))['resolution'],
                   translation=[float(v) for v in T[:3, 3]], rotation_quaternion=[float(w), float(x), float(y), float(z)])
calib = M / f'configs/examples/calib/{a.dataset}{a.tag}.yaml'
yaml.safe_dump({'cameras': cams, 'metadata': {
    'source': str(raw / 'extrinsics.json') + ' (T_ref_cam, cam_1 frame)', 'world': src,
    'note': 'videos undistorted (fisheye -> pinhole) by processing_rl/handover/undistort_split.py; true fps ~23.78'}},
    open(calib, 'w'), sort_keys=False)

takes = sorted(p.name for p in und.iterdir() if p.is_dir() and p.name.startswith('take_'))
for t in takes:
    d = M / 'data' / a.dataset / t / 'videos'; d.mkdir(parents=True, exist_ok=True)
    for c in EXO:
        l = d / f'{c}.mp4'
        if not l.exists(): os.symlink(und / t / f'{c}.mp4', l)
cap = {'capture_root': f'../../../data/{a.dataset}', 'calib': f'../calib/{a.dataset}{a.tag}.yaml', 'cam_fps': 24,
       'videos_subdir': 'videos', 'cams': EXO, 'sequences': {f'{i:03d}': {'name': t} for i, t in enumerate(takes)}}
json.dump(cap, open(M / f'configs/examples/captures/{a.dataset}.json', 'w'), indent=2)
print('wrote', calib, '; capture json with', len(takes), 'takes')
