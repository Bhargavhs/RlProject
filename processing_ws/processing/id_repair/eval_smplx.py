"""Ad-hoc: score a MaMMA ma_3d result against masks and physical sanity checks.

Per body:
  - in_any  : fraction of projected vertices inside the union of actor masks (ID-agnostic fit quality)
  - in_own  : fraction inside the mask of the matched actor in the reference masks (ID correctness)
  - foot_z  : median over frames of min vertex z (should be ~0 m in our Z-up mocap world)
  - height  : standing height proxy = max-min vertex z at the frame with largest extent
  - jump    : 99th percentile per-frame pelvis displacement (m) — ID switches show up as big jumps
Usage: python eval_smplx.py <ma_3d take dir> <reference ma_masks take dir> <calib yaml> [stride]
"""
import sys, glob, os, cv2, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from repair_mask_ids import load_calib

d3, mref, calib = sys.argv[1:4]; stride = int(sys.argv[4]) if len(sys.argv) > 4 else 5
cams = load_calib(calib)
bodies = sorted(glob.glob(f'{d3}/verts_joints_body_id-*.npz'))
V = [np.load(b)['pred_vertices'] for b in bodies]; J = [np.load(b)['pred_joints'] for b in bodies]
T = V[0].shape[0]; cam_names = sorted(cams)

def proj(c, X):
    cam = cams[c]; Xc = (X - cam['C']) @ cam['R']; u = Xc @ cam['K'].T
    return u[:, :2] / u[:, 2:], Xc[:, 2] > 0

def mask(c, f, k):
    m = cv2.imread(f'{mref}/{c}/masks/mask_{f:04d}_{k:02d}.png', 0)
    return None if m is None else m > 0

# match each body to a reference actor id by majority in_own over sampled frames
for bi, (v, j) in enumerate(zip(V, J)):
    scores = {1: [], 2: []}; any_ = []
    for f in range(0, T, stride):
        for c in cam_names:
            u, ok = proj(c, v[f, ::20]); u = np.round(u[ok]).astype(int)
            inb = (u[:, 0] >= 0) & (u[:, 0] < 1280) & (u[:, 1] >= 0) & (u[:, 1] < 720); u = u[inb]
            if len(u) == 0: continue
            ms = {k: mask(c, f, k) for k in (1, 2)}
            union = np.zeros((720, 1280), bool)
            for k, m in ms.items():
                if m is not None:
                    union |= m; scores[k].append(m[u[:, 1], u[:, 0]].mean())
            any_.append(union[u[:, 1], u[:, 0]].mean())
    own_id = max(scores, key=lambda k: np.mean(scores[k]) if scores[k] else 0)
    zmin = v[:, :, 2].min(1); ext = v[:, :, 2].max(1) - zmin
    pel = j[:, 0]; jump = np.linalg.norm(np.diff(pel, axis=0), axis=1)
    print(f'{os.path.basename(bodies[bi])}: actor={own_id}  in_any={np.mean(any_):.3f}  in_own={np.mean(scores[own_id]):.3f}  '
          f'in_other={np.mean(scores[3 - own_id]):.3f}  foot_z_med={np.median(zmin):+.3f}m  height~{ext.max():.2f}m  '
          f'pelvis jump p99={np.percentile(jump, 99)*100:.1f}cm max={jump.max()*100:.1f}cm')
