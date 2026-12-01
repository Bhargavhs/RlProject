"""Shared helpers for the RL_Project bottle tracker (paths, calib, projection, colour detection, hand frames)."""
import os as _rlp_os  # portable paths: see paths.env.example
_RLP_MRW = _rlp_os.environ.get('RLP_MULTIROBO_WS', '/home/justin/Documents/CISL-Projects/multirobo-workspace')
import os, sys, json, cv2, numpy as np
WS = f'{_RLP_MRW}'
M = f'{WS}/mamma'
sys.path.insert(0, f'{WS}/multiagent-data-processing/processing/id_repair')
from repair_mask_ids import load_calib  # noqa: E402

# Session selection (env RL_SESSION, default hand_over_test). Other sessions write under object_track/<session>/.
SESSION = os.environ.get('RL_SESSION', 'hand_over_test')
DS = f'rl_{SESSION}'
CALIB = f'{M}/configs/examples/calib/{DS}.yaml'
UND = f'{WS}/multiagent-video-data/RL_Project/{SESSION}_undistorted'
EXPORT = f'{WS}/multiagent-data-processing/processing_rl/export/{SESSION}'
ACTOR_MASKS = f'{M}/output/ma_masks/rl/{DS}'
# Object / table selection (env RL_OBJECT = teal | olive, RL_TABLE = pedestal | rolling; defaults = hand_over_test).
OBJECT = os.environ.get('RL_OBJECT', 'teal')
TABLE = os.environ.get('RL_TABLE', 'pedestal')
_OS = f'{WS}/multiagent-data-processing/processing_rl/object_scans'
if OBJECT == 'olive':   # new_hand_over_test (2026-11-26): 7.2 x 25 cm, dark olive body, stainless base / cap
    MESH = f'{_OS}/olive_bottle/olive_bottle.obj'; RADIUS, HALF_LEN = 0.036, 0.125
else:
    MESH = f'{_OS}/bottle/teal_bottle_meters.obj'; RADIUS, HALF_LEN = 0.045, 0.1524
BLOB_AREA_M2 = 2 * RADIUS * 2 * HALF_LEN          # projected bottle area (m^2) for blob-size gating
if TABLE == 'rolling':  # long folding table on casters (object_scans/rolling_table), fixed height, top 1.69 x 0.75 m
    TABLE_TOP_Z, TABLE_HALF_XY = 0.725, (0.846, 0.375)
else:                   # pedestal table (object_scans/table), telescoping top (dh)
    TABLE_TOP_Z, TABLE_HALF_XY = 0.832, (0.43, 0.27)
OUT = os.path.dirname(os.path.abspath(__file__))
if SESSION != 'hand_over_test': OUT = f'{OUT}/{SESSION}'
CAMS = ['cam_1', 'cam_2', 'cam_3']
IMG_W, IMG_H = 1920, 1080
# teal bottle: hue ~93 (OpenCV 0-180), saturated; blue jeans are hue ~102 and less saturated
HSV_LO, HSV_HI = (84, 115, 45), (99, 255, 255)
if OBJECT == 'olive': HSV_LO, HSV_HI = tuple(map(int, os.environ.get('RL_HSV_LO', '25,60,25').split(','))), tuple(map(int, os.environ.get('RL_HSV_HI', '45,255,200').split(',')))

# SMPL-X joint ids
L_WRIST, R_WRIST = 20, 21
L_PALM = [20, 25, 28, 31, 34]      # wrist, index1, middle1, pinky1, ring1
R_PALM = [21, 40, 43, 46, 49]


def project(cam, X):
    """X (...,3) world -> pixels (...,2), depth (...)"""
    Xc = (np.asarray(X) - cam['C']) @ cam['R']; u = Xc @ cam['K'].T
    return u[..., :2] / u[..., 2:3], Xc[..., 2]


def ray(cam, uv):
    d = cam['R'] @ np.linalg.solve(cam['K'], np.array([uv[0], uv[1], 1.0])); return cam['C'], d / np.linalg.norm(d)


def triangulate(rays):
    A = np.zeros((3, 3)); b = np.zeros(3)
    for o, d in rays:
        P = np.eye(3) - np.outer(d, d); A += P; b += P @ o
    X = np.linalg.solve(A, b)
    res = [np.linalg.norm((np.eye(3) - np.outer(d, d)) @ (X - o)) for o, d in rays]
    return X, max(res)


def teal_mask(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, HSV_LO, HSV_HI)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return m > 0


def palms(J):
    """J (2,N,127,3) -> palm centres (2 actors, 2 hands [L,R], N, 3)"""
    return np.stack([np.stack([J[a][:, L_PALM].mean(1), J[a][:, R_PALM].mean(1)]) for a in range(J.shape[0])])


def hand_frames(J):
    """Rigid hand frames from SMPL-X joints: (2 actors, 2 hands, N, 4, 4). x = wrist->middle1, z ~ index1->pinky1 x x."""
    out = np.zeros(J.shape[:2] + (0,))
    T = np.zeros((J.shape[0], 2, J.shape[1], 4, 4)); T[..., 3, 3] = 1
    for a in range(J.shape[0]):
        for h, (w, i1, m1, p1) in enumerate([(20, 25, 28, 31), (21, 40, 43, 46)]):
            x = J[a][:, m1] - J[a][:, w]; x /= np.linalg.norm(x, axis=-1, keepdims=True)
            s = J[a][:, i1] - J[a][:, p1]
            z = np.cross(x, s); z /= np.linalg.norm(z, axis=-1, keepdims=True); y = np.cross(z, x)
            T[a, h, :, :3, :3] = np.stack([x, y, z], -1); T[a, h, :, :3, 3] = J[a][:, w]
    return T


def load_mesh_vertices(path=MESH, exclude=('Carry', 'Loop', 'Hinge', 'Lid_hinge')):
    """Vertices of the bottle mesh (metres, mesh frame), optionally without the carry loop parts."""
    V, keep, cur = [], [], ''
    for l in open(path):
        if l.startswith('o '): cur = l.split()[1]
        elif l.startswith('v '):
            V.append(list(map(float, l.split()[1:4]))); keep.append(not any(e in cur for e in exclude))
    V = np.array(V); return V[np.array(keep)], V


def silhouette_points(n_ring=24):
    """Symmetric proxy: rings of the axisymmetric profile (radius vs z) sampled from the mesh (carry loop excluded)."""
    V, _ = load_mesh_vertices()
    r = np.linalg.norm(V[:, :2], axis=1); z = V[:, 2]
    zs = np.linspace(z.min(), z.max(), 16); pts = []
    th = np.linspace(0, 2 * np.pi, n_ring, endpoint=False)
    for z0 in zs:
        sel = np.abs(z - z0) < 0.012
        if not sel.any(): continue
        R = np.percentile(r[sel], 98)
        pts.append(np.c_[R * np.cos(th), R * np.sin(th), np.full(n_ring, z0)])
    return np.concatenate(pts)
