"""Shared helpers for the ego-camera <-> 3D person association (assoc/).

Everything session-specific comes from a session config JSON (see session_carry_table_4.json); nothing is hard-coded
here except the SMPL-X -> COCO-17 joint map and the fisheye (Kannala-Brandt KB4) model.
"""
import json
import sys
from itertools import permutations
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation as Rot

HERE = Path(__file__).resolve().parent


def load_cfg(path):
    cfg = json.load(open(path))
    root = Path(cfg['root'])
    def P(x):
        return Path(x) if str(x).startswith('/') else root / x
    cfg['P'] = P
    sys.path.insert(0, str(P(cfg['exo_time_module']).parent))
    return cfg


# ---------------------------------------------------------------- SMPL-X (127-joint export) -> COCO-17
# COCO: 0 nose 1 leye 2 reye 3 lear 4 rear 5 lsho 6 rsho 7 lelb 8 relb 9 lwri 10 rwri 11 lhip 12 rhip 13 lknee
#       14 rknee 15 lank 16 rank
SMPLX_COCO = np.array([55, 57, 56, 59, 58, 16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8])
HEAD, NECK, PELVIS, LSHO, RSHO = 15, 12, 0, 16, 17
COCO_EDGES = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
              (0, 5), (0, 6)]
# MaMMA locks the head: eyes/ears are unreliable (head orientation unknown) -> not used for geometry
COCO_USE = np.array([0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16])


def torso_frame(J):
    """J (..., 127, 3) -> R (..., 3, 3) columns = [forward, left, up] of the torso (the head is locked in MaMMA)."""
    up = J[..., NECK, :] - J[..., PELVIS, :]
    up /= np.linalg.norm(up, axis=-1, keepdims=True)
    left = J[..., LSHO, :] - J[..., RSHO, :]
    left -= (left * up).sum(-1, keepdims=True) * up
    left /= np.linalg.norm(left, axis=-1, keepdims=True)
    fwd = np.cross(left, up)
    return np.stack([fwd, left, up], -1)


# ---------------------------------------------------------------- KB4 fisheye (OpenCV fisheye model)
class KB4:
    def __init__(self, path):
        j = json.load(open(path))
        self.K = np.array(j['camera_matrix']['matrix_3x3'], float)
        self.D = np.array(j['distortion_coefficients'], float)
        self.W, self.H = j['image_width'], j['image_height']

    def _thd(self, th):
        k1, k2, k3, k4 = self.D
        t2 = th * th
        return th * (1 + k1 * t2 + k2 * t2 ** 2 + k3 * t2 ** 3 + k4 * t2 ** 4)

    def unproject(self, uv):
        """uv (..., 2) pixels -> unit rays (..., 3) in the camera frame (x right, y down, z forward)."""
        uv = np.asarray(uv, float)
        x = (uv[..., 0] - self.K[0, 2]) / self.K[0, 0]
        y = (uv[..., 1] - self.K[1, 2]) / self.K[1, 1]
        r = np.hypot(x, y)
        th = np.clip(r, 0, 1.5)
        for _ in range(30):   # Newton on theta_d(theta) = r
            k1, k2, k3, k4 = self.D
            t2 = th * th
            f = self._thd(th) - r
            df = 1 + 3 * k1 * t2 + 5 * k2 * t2 ** 2 + 7 * k3 * t2 ** 3 + 9 * k4 * t2 ** 4
            th = np.clip(th - f / df, 0, np.pi * 0.75)
        s = np.where(r > 1e-9, np.sin(th) / np.maximum(r, 1e-9), 1.0)
        return np.stack([x * s, y * s, np.cos(th)], -1)

    def project(self, Xc):
        """Xc (..., 3) camera-frame points -> pixels (..., 2); NaN behind 100 deg off-axis."""
        Xc = np.asarray(Xc, float)
        rxy = np.hypot(Xc[..., 0], Xc[..., 1])
        th = np.arctan2(rxy, Xc[..., 2])
        rd = self._thd(th)
        s = np.where(rxy > 1e-9, rd / np.maximum(rxy, 1e-9), 0)
        u = self.K[0, 0] * Xc[..., 0] * s + self.K[0, 2]
        v = self.K[1, 1] * Xc[..., 1] * s + self.K[1, 2]
        out = np.stack([u, v], -1)
        out[th > np.deg2rad(100)] = np.nan
        return out


# ---------------------------------------------------------------- exo pinhole calib (MaMMA yaml, undistorted videos)
def load_exo_calib(path):
    cams = {}
    for name, c in yaml.safe_load(open(path))['cameras'].items():
        fx, fy, cx, cy = c['intrinsics']; w, x, y, z = c['rotation_quaternion']
        cams[name] = dict(K=np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]]),
                          R=Rot.from_quat([x, y, z, w]).as_matrix(), C=np.array(c['translation'], float))
    return cams   # R = camera->world, C = centre


def exo_project(cam, X):
    Xc = (np.asarray(X) - cam['C']) @ cam['R']
    uv = Xc[..., :2] / Xc[..., 2:3] * np.array([cam['K'][0, 0], cam['K'][1, 1]]) + cam['K'][:2, 2]
    uv[Xc[..., 2] < 0.1] = np.nan
    return uv


def exo_ray(cam, uv):
    uv = np.asarray(uv, float)
    d = np.stack([(uv[..., 0] - cam['K'][0, 2]) / cam['K'][0, 0], (uv[..., 1] - cam['K'][1, 2]) / cam['K'][1, 1],
                  np.ones(uv.shape[:-1])], -1) @ cam['R'].T
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def triangulate(origins, dirs):
    A = np.zeros((3, 3)); b = np.zeros(3)
    for o, d in zip(origins, dirs):
        Pm = np.eye(3) - np.outer(d, d); A += Pm; b += Pm @ o
    return np.linalg.lstsq(A, b, rcond=None)[0]


# ---------------------------------------------------------------- data access
def load_take(cfg, take):
    e = np.load(cfg['P'](cfg['export_dir']) / f'{take}.npz', allow_pickle=True)
    return dict(J=e['joints'], exo=e['exo_frames'], n_views=e['n_views'], names=[str(x) for x in e['actor_names']],
                fps=float(e['fps']))


def ego_frame_map(cfg, take, cam):
    """exo frame -> raw ego frame of `cam` for a take (from the EgoHand per-take npz)."""
    h = np.load(cfg['P'](cfg['egohand_takes']) / take / f'hand_EgoCam_{cam}.npz', allow_pickle=True)
    return h


class EgoPersons:
    """YOLO-pose persons on the ego clip (EgoHand person_pose.py output); upright view (R: rotated clip)."""
    def __init__(self, cfg, cam):
        c = cfg['ego'][cam]
        d = np.load(cfg['P'](c['persons']))
        self.frames, self.kp, self.box = d['frames'], d['kp'], d['box']
        self.A = c['clip_start']
        self.cal = KB4(cfg['P'](c['intrinsics_upright']))

    def at_raw(self, raw_f):
        k = raw_f - self.A
        i = np.searchsorted(self.frames, k)
        if i >= len(self.frames) or self.frames[i] != k: return None
        return self.kp[i], self.box[i]


def ego_timing(cfg):
    T = json.load(open(cfg['P'](cfg['timing'])))
    return T


def all_perms(n):
    return [np.array(p) for p in permutations(range(n))]


def assignment_stats(C, n_boot_costs=None):
    """C (cams x bodies) cost -> best perm, second best perm, margin, and per-perm totals."""
    nc, nb = C.shape
    perms = list(permutations(range(nb), nc))
    tot = np.array([C[np.arange(nc), list(p)].sum() for p in perms])
    o = np.argsort(tot)
    best, second = perms[o[0]], perms[o[1]]
    return dict(best=list(map(int, best)), second=list(map(int, second)), best_cost=float(tot[o[0]]),
                second_cost=float(tot[o[1]]), margin=float(tot[o[1]] - tot[o[0]]))
