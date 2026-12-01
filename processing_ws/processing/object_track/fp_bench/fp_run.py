"""FoundationPose single-camera baseline (runs INSIDE the foundationpose docker image, cwd = FoundationPose repo).

For one camera: register on frame 0 with the SAM2 box mask, then track_one on every following frame.
Depth: DA3 metric depth (resized to full res), or RGB-only tracking after a DA3-depth registration on frame 0.
Mesh: our metric cuboid, subdivided, uniformly coloured with the mean box colour from frame 0.
Usage: python fp_run.py --videos D --calib Y --box_spec J --box_masks D --da3 D --cam cam_1 --mode da3|rgb --out file.npz
Saves T_cam_obj (N,4,4) and timing.
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.getcwd())
import cv2, numpy as np, trimesh, yaml
from estimater import *  # FoundationPose

ap = argparse.ArgumentParser()
for k in ('videos', 'calib', 'box_spec', 'box_masks', 'da3', 'cam', 'mode', 'out'): ap.add_argument('--' + k, required=True)
ap.add_argument('--est_refine_iter', type=int, default=5); ap.add_argument('--track_refine_iter', type=int, default=2)
a = ap.parse_args()
set_logging_format(); set_seed(0)

c = yaml.safe_load(open(a.calib))['cameras'][a.cam]; fx, fy, cx, cy = c['intrinsics']
K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])
dims = json.load(open(a.box_spec))['dims_m']
cap = cv2.VideoCapture(f'{a.videos}/{a.cam}.mp4'); frames = []
while True:
    ok, im = cap.read()
    if not ok: break
    frames.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
n = len(frames); H, W = frames[0].shape[:2]
mask0 = cv2.imread(f'{a.box_masks}/{a.cam}/0000.png', 0) > 0
col = frames[0][mask0].mean(0).astype(np.uint8)
mesh = trimesh.creation.box(extents=dims)
for _ in range(4): mesh = mesh.subdivide()
mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, vertex_colors=np.tile(np.r_[col, 255], (len(mesh.vertices), 1)))

D = np.load(f'{a.da3}/{a.cam}_depth.npy').astype(np.float32)
da3_of = lambda f: cv2.resize(D[f], (W, H), interpolation=cv2.INTER_LINEAR)
# 'da3': DA3 depth everywhere. 'rgb': DA3 depth only for the frame-0 registration (FP needs depth to
# guess the initial translation), then RGB-only tracking with zero depth (CARI4D's RGB-only candidates).
depth_of = da3_of if a.mode == 'da3' else (lambda f: da3_of(f) if f == 0 else np.zeros((H, W), np.float32))

scorer = ScorePredictor(); refiner = PoseRefinePredictor(); glctx = dr.RasterizeCudaContext()
est = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh, scorer=scorer, refiner=refiner,
                     debug_dir='/tmp/fp_debug', debug=0, glctx=glctx)
poses = np.zeros((n, 4, 4)); t0 = time.time()
for f in range(n):
    if f == 0:
        poses[f] = est.register(K=K, rgb=frames[f], depth=depth_of(f), ob_mask=mask0, iteration=a.est_refine_iter)
    else:
        poses[f] = est.track_one(rgb=frames[f], depth=depth_of(f), K=K, iteration=a.track_refine_iter)
dt = time.time() - t0
os.makedirs(os.path.dirname(a.out), exist_ok=True)
np.savez(a.out, T_cam_obj=poses, cam=a.cam, mode=a.mode, sec_per_frame=dt / n)
print(f'{a.cam} {a.mode}: {n} frames, {dt / n * 1000:.0f} ms/frame -> {a.out}')
