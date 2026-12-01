"""Hand pose RELATIVE TO THE TABLE TOP from one egocentric camera (carry_table_test, 2026-11-17).

Same idea as ego_hand_object.py (bottle): the ego camera sees the holding hands and the object together, so both can be
put in the camera frame without the camera's world pose. Here the object is the table top, a 0.852 x 0.52 m light-wood
rectangle that fills much of the view: its known size makes the fit metric (6-DoF, not 5).

Per take frame and ego camera (C, H):
  top   6-DoF pose of the top surface in the camera frame, fitted to a wood-colour mask (HSV) of the raw KB4 fisheye
        image: the projected rectangle (edges densely sampled through the fisheye model) filled, occlusion-aware IoU
        (pixels near the projected EgoHand joints are unknown; outside the image is unknown), Nelder-Mead from the
        previous frame (first frame: grid over distance / yaw / pitch). Top frame: origin = centre of the top surface,
        x along the NEAR long edge (the wearer's), y away from the wearer (towards the far edge), z up.
  hand  EgoHand joints + cam_t (camera frame) -> top frame.
Output egohand/carry_table/takes/<take>/ego_table_<cam>.npz:
  T_cam_top (N,4,4), iou (N,), hand_kp_top (N, 2, 25, 3) SOMA-25 joints in the top frame (NaN where EgoHand has no
  prediction), hand_conf (N, 2) from egohand_to_inspire, ego_frames (N,).

  python ego_table_fit.py --take take_05 --cam C [--overlay out.mp4]
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as Rot

HERE = os.path.dirname(os.path.abspath(__file__))
P_RL = os.path.dirname(HERE)
VID = f"{P_RL}/carry_table/raw/EgoCam_{{cam}}.MP4"
HX, HY = 0.426, 0.26
SC = 0.25

ap = argparse.ArgumentParser()
ap.add_argument("--take", default="take_05")
ap.add_argument("--cam", default="C")
ap.add_argument("--overlay", default=None)
ap.add_argument("--session", default="carry_table")
a = ap.parse_args()

kb = json.load(open(os.path.join(HERE, f"intrinsics_EgoCam_{a.cam}_kb4.json")))
K = np.array(kb["camera_matrix"]["matrix_3x3"], np.float64)
Dk = np.array(kb["distortion_coefficients"], np.float64).reshape(4, 1)
Ks = K.copy(); Ks[:2] *= SC
W, H = int(1920 * SC), int(1080 * SC)
hf = np.load(os.path.join(HERE, a.session, "takes", a.take, f"hand_EgoCam_{a.cam}.npz"))
ego_frames = hf["ego_frames"]; N = len(ego_frames)
res = {s: np.load(os.path.join(HERE, a.session, "out", f"EgoCam_{a.cam}", f"{s}_results.npz")) for s in ("left", "right")}
lut = {s: {int(f): i for i, f in enumerate(res[s]["frame_names"])} for s in res}
t_ = np.linspace(0, 1, 40)
EDGE = np.concatenate([np.stack([-HX + 2 * HX * t_, -HY + 0 * t_], 1), np.stack([HX + 0 * t_, -HY + 2 * HY * t_], 1),
                       np.stack([HX - 2 * HX * t_, HY + 0 * t_], 1), np.stack([-HX + 0 * t_, HY - 2 * HY * t_], 1)])
EDGE3 = np.c_[EDGE, np.zeros(len(EDGE))]


def proj(X):
    X = np.asarray(X, np.float64).reshape(-1, 3)
    uv, _ = cv2.fisheye.projectPoints(X.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), Ks, Dk)
    return uv.reshape(-1, 2), X[:, 2]


def pose_T(p):
    T = np.eye(4); T[:3, :3] = Rot.from_rotvec(p[3:]).as_matrix(); T[:3, 3] = p[:3]; return T


def render(p):
    T = pose_T(p); X = EDGE3 @ T[:3, :3].T + T[:3, 3]
    if (X[:, 2] < 0.05).any():
        return None
    uv, _ = proj(X)
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.round(uv).astype(np.int32)], 1)
    return m.astype(bool)


def wood_mask(im):
    hsv = cv2.cvtColor(cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = ((h >= 10) & (h <= 28) & (s >= 45) & (s <= 150) & (v >= 140)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return np.zeros((H, W), bool)
    return lab == 1 + np.argmax(st[1:, 4])


def hands_cam(e):
    out = np.full((2, 25, 3), np.nan)
    for h, s in enumerate(("left", "right")):
        i = lut[s].get(int(e))
        if i is not None:
            out[h] = res[s]["joints"][i] + res[s]["cam_t"][i]
    return out


def unknown(hc):
    u = np.zeros((H, W), np.uint8)
    for h in range(2):
        if np.isnan(hc[h, 0, 0]):
            continue
        uv, z = proj(hc[h])
        for (x, y), zz in zip(uv, z):
            if zz > 0:
                cv2.circle(u, (int(x), int(y)), 12, 1, -1)
    return u.astype(bool)


def iou(p, m, unk):
    r = render(p)
    if r is None:
        return 0.0
    v = ~unk
    inter = (r & m & v).sum(); uni = ((r | m) & v).sum()
    return inter / uni if uni else 0.0


def fit(p0, m, unk, prev=None, steps=(0.03, 0.03, 0.03, 0.05, 0.05, 0.05)):
    def cost(p):
        c = 1 - iou(p, m, unk)
        if prev is not None:
            c += 0.2 * np.linalg.norm(p[:3] - prev[:3]) + 0.05 * np.linalg.norm(p[3:] - prev[3:])
        return c
    r = minimize(cost, p0, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-5, maxiter=800,
                 initial_simplex=np.vstack([p0, p0 + np.diag(steps)])))
    return r.x, 1 - r.fun


def init_grid(m, unk):
    """Top centre on the ray through the wood mask's centroid at a few distances; orientation from a grid of pitch (both
    signs) / yaw about a base where the top's x = camera x, y = camera forward, z = -camera y (up)."""
    ys, xs = np.nonzero(m)
    ray = cv2.fisheye.undistortPoints(np.array([[[xs.mean(), ys.mean()]]], np.float64), Ks, Dk).reshape(2)
    ray = np.r_[ray, 1.0]; ray /= np.linalg.norm(ray)
    R0 = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
    best = None
    for dist in (0.5, 0.7, 0.9, 1.1):
        for pitch in (-75, -60, -45, -30, 30, 45, 60, 75):
            for yaw in (-25, 0, 25):
                R = Rot.from_euler("y", yaw, degrees=True).as_matrix() @ Rot.from_euler("x", pitch, degrees=True).as_matrix() @ R0
                p = np.r_[dist * ray, Rot.from_matrix(R).as_rotvec()]
                v = iou(p, m, unk)
                if best is None or v > best[1]:
                    best = (p, v)
    p, v = fit(best[0], m, unk, steps=(0.08, 0.08, 0.08, 0.2, 0.2, 0.2))
    return p, v


cap = cv2.VideoCapture(VID.format(cam=a.cam))
cap.set(cv2.CAP_PROP_POS_FRAMES, int(ego_frames[0]))
cur = int(ego_frames[0])
P = np.full((N, 6), np.nan); IOU = np.zeros(N); KP = np.full((N, 2, 25, 3), np.nan)
vw = None
prev = None
for i, e in enumerate(ego_frames):
    e = int(e)
    if e < cur:
        cap.set(cv2.CAP_PROP_POS_FRAMES, e); cur = e
    while cur <= e:
        ok, im = cap.read(); cur += 1
    m = wood_mask(im); hc = hands_cam(e); unk = unknown(hc)
    if m.sum() < 0.02 * W * H:
        continue
    if prev is None:
        p, v = init_grid(m, unk)
    else:
        p, v = fit(prev, m, unk, prev)
        if v < 0.8:  # re-init if the track got lost
            p2, v2 = init_grid(m, unk)
            if v2 > v + 0.05:
                p, v = p2, v2
    P[i], IOU[i] = p, v; prev = p
    T = pose_T(p); Ti = np.linalg.inv(T)
    for h in range(2):
        if not np.isnan(hc[h, 0, 0]):
            KP[i, h] = hc[h] @ Ti[:3, :3].T + Ti[:3, 3]
    if i % 25 == 0:
        print(f"{a.cam} {i}/{N} ego {e}: IoU {v:.3f} top centre (cam) {p[:3].round(3)}", flush=True)
    if a.overlay:
        vis = cv2.resize(im, (W * 2, H * 2))
        uv, _ = proj(EDGE3 @ T[:3, :3].T + T[:3, 3])
        cv2.polylines(vis, [np.round(uv * 2).astype(np.int32)], True, (255, 0, 255), 2)
        near = proj(np.array([[-HX, -HY, 0], [HX, -HY, 0]]) @ T[:3, :3].T + T[:3, 3])[0]
        cv2.line(vis, tuple((near[0] * 2).astype(int)), tuple((near[1] * 2).astype(int)), (0, 255, 255), 3)
        for h in range(2):
            if not np.isnan(hc[h, 0, 0]):
                for (x, y) in proj(hc[h])[0]:
                    cv2.circle(vis, (int(2 * x), int(2 * y)), 3, (0, 0, 255), -1)
        cv2.putText(vis, f"{a.cam} {a.take} f{i} IoU {v:.2f}", (10, 30), 0, 0.8, (0, 255, 255), 2)
        if vw is None:
            vw = cv2.VideoWriter(a.overlay, cv2.VideoWriter_fourcc(*"mp4v"), 15, (vis.shape[1], vis.shape[0]))
        vw.write(vis)
if vw is not None:
    vw.release()
T_all = np.stack([pose_T(p) if not np.isnan(p[0]) else np.full((4, 4), np.nan) for p in P])
out = os.path.join(HERE, a.session, "takes", a.take, f"ego_table_{a.cam}.npz")
np.savez(out, T_cam_top=T_all, iou=IOU, hand_kp_top=KP, hand_conf=hf["hand_conf"], ego_frames=ego_frames,
         frame="top: origin top-surface centre, x along the wearer's near long edge, y away from the wearer, z up")
print(f"wrote {out}; IoU p10/50/90 {np.percentile(IOU[IOU > 0], [10, 50, 90]).round(3)}, fitted {int((IOU > 0).sum())}/{N}")
