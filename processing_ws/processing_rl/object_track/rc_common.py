"""Shared paths/helpers for the x3 robot tracker (robot_carry_test). Calib world = export world - [0,0,floor_shift]."""
import os as _rlp_os  # portable paths: see paths.env.example
_RLP_ROOT = _rlp_os.environ.get('RLP_ROOT') or _rlp_os.path.normpath(_rlp_os.path.join(_rlp_os.path.dirname(_rlp_os.path.abspath(__file__)), '../../..'))
_RLP_SSD = _rlp_os.environ.get('RLP_SSD', '/media/bhargav/Extreme SSD')
import os, sys, glob, cv2, numpy as np
from scipy.spatial.transform import Rotation as Rot
HOME = f'{_RLP_ROOT}'
M = f'{HOME}/mamma'
sys.path.insert(0, f'{HOME}/processing_ws/processing/id_repair')
from repair_mask_ids import load_calib  # noqa: E402
SESSION = 'robot_carry_test'; DS = f'rl_{SESSION}'
CALIB = f'{M}/configs/examples/calib/{DS}.yaml'
UND = f'{_RLP_SSD}/RL_Project/{SESSION}_undistorted'
EXPORT = f'{HOME}/processing_ws/processing_rl/export/{SESSION}'
ACTOR_MASKS = f'{M}/output/ma_masks/rl/{DS}'
MESH = f'{_RLP_SSD}/object_scans/x3_robot/x3_v2_robot_lowpoly.obj'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), SESSION)
CAMS = ['cam_1', 'cam_2', 'cam_3']; IMG_W, IMG_H = 1920, 1080
L_PALM = [20, 25, 28, 31, 34]; R_PALM = [21, 40, 43, 46, 49]


def project(cam, X):
    Xc = (np.asarray(X) - cam['C']) @ cam['R']; u = Xc @ cam['K'].T
    return u[..., :2] / u[..., 2:3], Xc[..., 2]


def load_parts():
    parts, cur = {}, None
    for l in open(MESH):
        if l.startswith('o '): cur = l.split()[1]; parts[cur] = []
        elif l.startswith('v '): parts[cur].append(list(map(float, l.split()[1:4])))
    out = {}
    for k, v in parts.items():   # keep only convex-hull vertices of each part (silhouette = union of part hulls)
        v = np.array(v)
        from scipy.spatial import ConvexHull
        out[k] = v[ConvexHull(v).vertices]
    return out


PARTS = load_parts()


def load_take(take):
    d = np.load(f'{EXPORT}/{take}.npz', allow_pickle=True)
    J = d['joints'].copy(); dz = float(d['floor_shift_m']); J[..., 2] -= dz     # -> calib world
    return J, dz, d


def palms(J):
    return np.stack([np.stack([J[a][:, L_PALM].mean(1), J[a][:, R_PALM].mean(1)]) for a in range(J.shape[0])])  # (2,2,N,3)


def actor_occ(take, c, f):
    occ = np.zeros((IMG_H, IMG_W), np.uint8)
    for p in glob.glob(f'{ACTOR_MASKS}/{take}/{c}/masks/mask_{f:04d}_*.png'): occ |= (cv2.imread(p, 0) > 0).astype(np.uint8)
    return occ


def make_T(R, t):
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t; return T


def T_rest(x, y, yaw, z=0.0):
    return make_T(Rot.from_euler('z', yaw).as_matrix(), [x, y, z])


def render(cam, T, shape=(IMG_H, IMG_W), scale=1.0, offset=(0, 0)):
    m = np.zeros(shape, np.uint8)
    for k, V in PARTS.items():
        X = V @ T[:3, :3].T + T[:3, 3]; u, d = project(cam, X)
        if (d < 0.2).any(): continue
        u = (u - offset) * scale
        cv2.fillConvexPoly(m, cv2.convexHull(u.astype(np.float32)).astype(np.int32), 1)
    return m.astype(bool)
