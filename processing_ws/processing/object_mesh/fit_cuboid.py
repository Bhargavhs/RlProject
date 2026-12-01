"""Fit a metric, floor-resting cuboid to multi-view box silhouettes; export mesh + pose.

Params: x, y (floor-plane centre), yaw, w, d, h; box bottom at z=0 (Z-up world).
Loss: mean over cams of (1 - IoU) between the projected cuboid hull and the (multi-frame
majority) box mask, with pixels covered by actor masks treated as unknown.
Usage: python fit_cuboid.py <calib yaml> <box mask dir> <actor ma_masks take dir> <out prefix> <frames comma-sep> [video dir]
"""
import sys, os, glob, itertools, cv2, numpy as np, trimesh
from scipy.optimize import minimize
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'id_repair')); from repair_mask_ids import load_calib
calib, bdir, adir, out = sys.argv[1:5]; frames = [int(f) for f in sys.argv[5].split(',')]
cams = load_calib(calib); names = sorted(cams); H, W = 720, 1280
obs, valid = {}, {}
for c in names:
    ms = [cv2.imread(f'{bdir}/{c}_{f:04d}.png', 0) > 0 for f in frames if os.path.exists(f'{bdir}/{c}_{f:04d}.png')]
    obs[c] = np.mean(ms, 0) > 0.5
    occ = np.zeros((H, W), bool)
    for f in frames:
        for p in glob.glob(f'{adir}/{c}/masks/mask_{f:04d}_*.png'): occ |= cv2.imread(p, 0) > 0
    valid[c] = ~cv2.dilate(occ.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    ys, xs = np.nonzero(obs[c]); x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    pad = 80; obs[c + '_roi'] = (max(0, y0 - pad), min(H, y1 + pad), max(0, x0 - pad), min(W, x1 + pad))

def corners(p):
    x, y, yaw, w, d, h = p; cz, sz = np.cos(yaw), np.sin(yaw)
    loc = np.array([[sx * w / 2, sy * d / 2, z] for sx in (-1, 1) for sy in (-1, 1) for z in (0, h)])
    R = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]); return loc @ R.T + [x, y, 0]

def render(c, p):
    cam = cams[c]; X = corners(p); Xc = (X - cam['C']) @ cam['R']; u = Xc @ cam['K'].T; u = u[:, :2] / u[:, 2:]
    m = np.zeros((H, W), np.uint8); cv2.fillConvexPoly(m, cv2.convexHull(u.astype(np.float32)).astype(np.int32), 1); return m.astype(bool)

def loss(p):
    if min(p[3:]) < 0.05: return 2.0
    L = []
    for c in names:
        y0, y1, x0, x1 = obs[c + '_roi']; r = render(c, p)[y0:y1, x0:x1]; o = obs[c][y0:y1, x0:x1]; v = valid[c][y0:y1, x0:x1]
        L.append(1 - (r & o & v).sum() / max(1, ((r | o) & v).sum()))
    return np.mean(L)

# init: triangulate mask centroids -> floor position
A = np.zeros((3, 3)); b = np.zeros(3)
for c in names:
    ys, xs = np.nonzero(obs[c]); cam = cams[c]
    d = cam['R'] @ np.linalg.solve(cam['K'], [xs.mean(), ys.mean(), 1]); d /= np.linalg.norm(d); P = np.eye(3) - np.outer(d, d); A += P; b += P @ cam['C']
c0 = np.linalg.solve(A, b); print('triangulated box centroid', c0.round(3))
best = None
for yaw0 in np.radians(np.arange(0, 90, 15)):
    for s0 in (0.3, 0.45):
        r = minimize(loss, [c0[0], c0[1], yaw0, s0, s0 * 0.8, max(0.15, 2 * c0[2])], method='Nelder-Mead',
                     options=dict(xatol=1e-4, fatol=1e-5, maxiter=3000))
        if best is None or r.fun < best.fun: best = r
p = best.x; x, y, yaw, w, d, h = p
print(f'loss {best.fun:.3f}')
for c in names:
    y0, y1, x0, x1 = obs[c + '_roi']; r = render(c, p); v = valid[c]; o = obs[c]
    print(f'  {c}: IoU {(r & o & v).sum() / ((r | o) & v).sum():.3f}')
print(f'cuboid: w={w:.3f} d={d:.3f} h={h:.3f} m, centre=({x:.3f},{y:.3f},{h/2:.3f}), yaw={np.degrees(yaw):.1f} deg')

mesh = trimesh.creation.box(extents=[w, d, h]); mesh.export(out + '_mesh.obj')  # object frame: centred at box centre
T = np.eye(4); cz, sz = np.cos(yaw), np.sin(yaw); T[:3, :3] = [[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]; T[:3, 3] = [x, y, h / 2]
np.savez(out + '_pose.npz', T_world_obj=T, extents=[w, d, h], frames=frames, calib=os.path.abspath(calib), iou_loss=best.fun)
tiles = []; vdir = sys.argv[6] if len(sys.argv) > 6 else None
EDGES = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count('1') == 1]
for c in names:
    if vdir:
        cap = cv2.VideoCapture(f'{vdir}/{c}.mp4'); cap.set(1, frames[0]); vis = cap.read()[1]
        cam = cams[c]; X = corners(p); u = ((X - cam['C']) @ cam['R']) @ cam['K'].T; u = (u[:, :2] / u[:, 2:]).astype(int)
        for i, j in EDGES: cv2.line(vis, tuple(u[i]), tuple(u[j]), (0, 255, 0), 2)
        y0, y1, x0, x1 = obs[c + '_roi']; vis = vis[y0:y1, x0:x1]
    else:
        vis = np.dstack([obs[c] * 255, render(c, p) * 255, (~valid[c]) * 120]).astype(np.uint8)
    tiles.append(cv2.resize(vis, (480, int(480 * vis.shape[0] / vis.shape[1]))))
hmax = max(t.shape[0] for t in tiles); tiles = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
cv2.imwrite(out + '_fit.png', np.hstack(tiles)); print('wrote', out + '_mesh.obj', out + '_pose.npz')
