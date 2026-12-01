"""Prepare a multiagent-video-data session for MaMMA.

- Calib YAML (MaMMA schema: T_world_cam, [w,x,y,z], OpenCV cam) from the verified
  extrinsics npz, re-expressed from OptiTrack Y-up to Z-up world (x, y, z) -> (x, -z, y).
- Symlinks videos into <mamma>/data/<dataset>/<take>/videos/cam_{1,2,3}.mp4
- Capture JSON listing all takes.
Usage: python prep_mamma.py [session=26-7-8]
"""
import os as _rlp_os  # portable paths: see paths.env.example
_RLP_MRW = _rlp_os.environ.get('RLP_MULTIROBO_WS', '/home/justin/Documents/CISL-Projects/multirobo-workspace')
import json, os, sys, yaml, numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation as Rot

WS = Path(f'{_RLP_MRW}')
session = sys.argv[1] if len(sys.argv) > 1 else '26-7-8'
src = WS / 'multiagent-video-data/sensor-data-undistorted' / session
ext = np.load(Path(__file__).parent / f'extrinsics_{session}_T_world_cam.npz')
intr = yaml.safe_load(open(src / 'mocap_eyehand_cam123_extrinsics.yml'))['cameras']
dataset = f'multiagent_{session.replace("-", "_")}'
mamma = WS / 'mamma'

A = np.eye(4); A[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]  # Y-up world -> Z-up world
cams = {}
for c in ('cam_1', 'cam_2', 'cam_3'):
    T = A @ ext[c]
    x, y, z, w = Rot.from_matrix(T[:3, :3]).as_quat()
    cams[c] = dict(camera_model='pinhole', distortion_model='radtan',
                   intrinsics=[float(v) for v in intr[c]['intrinsics']], distortion_coeffs=[0.0] * 4,
                   resolution=[1280, 720], translation=[float(v) for v in T[:3, 3]],
                   rotation_quaternion=[float(w), float(x), float(y), float(z)])
calib = mamma / f'configs/examples/calib/{dataset}.yaml'
yaml.safe_dump({'cameras': cams, 'metadata': {
    'source': f'multiagent-data-processing/processing/extrinsics_{session}_T_world_cam.npz',
    'world': 'mocap world rotated Y-up -> Z-up: (x,y,z)->(x,-z,y), meters',
    'note': 'cam_1 includes rotfix rotvec deg (-13.5,-49.14,-0.35); videos already undistorted'}},
    open(calib, 'w'), sort_keys=False)

takes = sorted((p.name for p in src.iterdir() if p.is_dir() and p.name.isdigit()), key=int)
for t in takes:
    d = mamma / 'data' / dataset / f'take_{int(t):02d}' / 'videos'; d.mkdir(parents=True, exist_ok=True)
    for c in (1, 2, 3):
        l = d / f'cam_{c}.mp4'
        if not l.exists(): os.symlink(src / t / f'cam_{c}.mp4', l)
cap = {'capture_root': f'../../../data/{dataset}', 'calib': f'../calib/{dataset}.yaml', 'cam_fps': 30,
       'videos_subdir': 'videos', 'cams': list(cams),
       'sequences': {f'{i:03d}': {'name': f'take_{int(t):02d}'} for i, t in enumerate(takes)}}
json.dump(cap, open(mamma / f'configs/examples/captures/{dataset}.json', 'w'), indent=2)
print('wrote', calib, 'and capture json;', len(takes), 'takes')
