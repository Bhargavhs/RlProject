"""Hand pose RELATIVE TO THE BOTTLE from one egocentric camera (2026-11-17).

Why: the world-frame human hand (SMPL-X wrist / palm roll + EgoHand finger shape) sits 2.9 cm (median, p90 7.3 cm) off
the exo-tracked bottle while held, and its thumb's place around the bottle can't be trusted. The ego camera sees the
holding hand and the bottle together, so both can be expressed in the SAME camera frame without the camera's world pose
(unknown: MaMMA locks the head rotation, and H's camera rarely sees the partner).

Per take frame and ego camera (C, H):
  bottle  5-DoF (centre + axis; spin unobservable) fitted to the teal colour mask in the raw KB4 fisheye image: silhouette =
          convex hull of the projected axisymmetric profile (object_track/bt_common.silhouette_points), occlusion-aware
          (pixels covered by the projected EgoHand hand meshes are unknown), Nelder-Mead on 1 - IoU from several starts
          (both axis signs) + a temporal prior.
  hand    EgoHand joints / vertices + cam_t (camera frame, the same frame egohand_to_inspire projects with).
Output egohand/takes_v2/<take>/ego_hand_object_<cam>.npz:
  bottle_c (N,3), bottle_axis (N,3) camera frame; iou (N,); hand_kp_obj (N, 2, 25, 3) EgoHand joints in the bottle frame
  (z = axis, x towards the wrist so the spin is fixed by the hand), valid (N, 2), plus the frames used.

  python ego_hand_object.py --take take_03 --cam H [--frames A B] [--overlay out.mp4]
"""
import os as _rlp_os  # portable paths: see paths.env.example
_RLP_MRW = _rlp_os.environ.get('RLP_MULTIROBO_WS', '/home/justin/Documents/CISL-Projects/multirobo-workspace')
import argparse
import json
import os
import sys

import cv2
import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
P_RL = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(P_RL, "object_track"))
from bt_common import silhouette_points, teal_mask  # noqa: E402

WS = f"{_RLP_MRW}"
VID = f"{WS}/multiagent-video-data/RL_Project/hand_over_test/EgoCam_{{cam}}.MP4"
HZ = 0.1524  # mesh z of the bottle's mid-height
PROF = silhouette_points() - [0, 0, HZ]  # profile rings about the centre, axis = local z
SC = 0.5  # work at half resolution

ap = argparse.ArgumentParser()
ap.add_argument("--take", default="take_03")
ap.add_argument("--cam", default="H")
ap.add_argument("--frames", type=int, nargs=2, default=None, help="take (exo) frame range [A, B)")
ap.add_argument("--overlay", default=None)
ap.add_argument("--out", default=None)
a = ap.parse_args()

kb = json.load(open(os.path.join(HERE, f"intrinsics_EgoCam_{a.cam}_kb4.json")))
K = np.array(kb["camera_matrix"]["matrix_3x3"], np.float64)
Dk = np.array(kb["distortion_coefficients"], np.float64).reshape(4, 1)
Ks = K.copy(); Ks[:2] *= SC
W, H = int(1920 * SC), int(1080 * SC)
hf = np.load(os.path.join(HERE, "takes_v2", a.take, f"hand_EgoCam_{a.cam}.npz"))
ego_frames = hf["ego_frames"]
N = len(ego_frames)
res = {s: np.load(os.path.join(HERE, "out", f"EgoCam_{a.cam}", f"{s}_results.npz")) for s in ("left", "right")}
lut = {s: {int(f): i for i, f in enumerate(res[s]["frame_names"])} for s in res}


def proj(X):
    """camera-frame points (n,3) -> half-res pixels (n,2) (KB4 fisheye)."""
    uv, _ = cv2.fisheye.projectPoints(np.asarray(X, np.float64).reshape(-1, 1, 3), np.zeros(3), np.zeros(3), Ks, Dk)
    return uv.reshape(-1, 2)


def unproj(uv):
    """half-res pixels (n,2) -> unit rays (n,3)."""
    p = cv2.fisheye.undistortPoints(np.asarray(uv, np.float64).reshape(-1, 1, 2), Ks, Dk).reshape(-1, 2)
    r = np.c_[p, np.ones(len(p))]
    return r / np.linalg.norm(r, axis=1, keepdims=True)


def frame_from_axis(ax):
    ax = ax / np.linalg.norm(ax)
    e1 = np.cross(ax, [1.0, 0, 0]) if abs(ax[0]) < 0.9 else np.cross(ax, [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    return np.stack([e1, np.cross(ax, e1), ax], 1)


def sil(c, ax):
    X = PROF @ frame_from_axis(ax).T + c
    if (X[:, 2] < 0.05).any():
        return None
    hull = cv2.convexHull(proj(X).astype(np.float32))
    m = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(m, hull.astype(np.int32), 1)
    return m > 0, hull


def hands_cam(e):
    """EgoHand joints / vertices of both hands in the camera frame (None if absent)."""
    out = {}
    for s in ("left", "right"):
        i = lut[s].get(int(e))
        if i is None:
            out[s] = None
            continue
        R = res[s]
        out[s] = (R["joints"][i] + R["cam_t"][i], R["vertices"][i] + R["cam_t"][i])
    return out


def ang2axis(t, p):
    return np.array([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)])


def axis2ang(ax):
    return np.arccos(np.clip(ax[2], -1, 1)), np.arctan2(ax[1], ax[0])


cap = cv2.VideoCapture(VID.format(cam=a.cam))
f0, f1 = a.frames if a.frames else (0, N)
BC = np.full((N, 3), np.nan); BA = np.full((N, 3), np.nan); IOU = np.zeros(N); KPO = np.full((N, 2, 25, 3), np.nan)
prev = None
vw = None
for f in range(f0, f1):
    e = int(ego_frames[f])
    cap.set(cv2.CAP_PROP_POS_FRAMES, e)
    ok, img = cap.read()
    if not ok:
        continue
    img = cv2.resize(img, (W, H))
    tm = teal_mask(img)
    n_, lab, st, _ = cv2.connectedComponentsWithStats(tm.astype(np.uint8))
    hc = hands_cam(e)
    unk = np.zeros((H, W), np.uint8)
    for s, v in hc.items():
        if v is not None:
            for p in proj(v[1][::3]).astype(int):
                if 0 <= p[0] < W and 0 <= p[1] < H:
                    cv2.circle(unk, tuple(p), 6, 1, -1)
    unk = unk > 0
    if n_ < 2 or st[1:, 4].max() < 300:
        prev = None
        continue
    k = 1 + int(np.argmax(st[1:, 4]))
    blob = lab == k
    known = ~unk | blob  # teal pixels are evidence even under the hand
    ys, xs = np.nonzero(blob)
    pts = np.c_[xs, ys].astype(np.float64)
    mu = pts.mean(0)
    ev, evec = np.linalg.eigh(np.cov((pts - mu).T))
    # init: the blob's long axis spans the bottle height at depth d; ray through the blob centre
    L = 4 * np.sqrt(ev[-1])
    rays = unproj(np.stack([mu - 0.5 * L * evec[:, -1], mu + 0.5 * L * evec[:, -1], mu]))
    ang = np.arccos(np.clip(rays[0] @ rays[1], -1, 1))
    d0 = float(np.clip(2 * HZ / max(ang, 1e-3), 0.2, 2.0))
    starts = []
    a_img = rays[1] * d0 - rays[0] * d0
    for sgn in (1, -1):
        if prev is not None and sgn * a_img @ prev[1] < 0:
            continue
        starts.append((rays[2] * d0, sgn * a_img / np.linalg.norm(a_img)))
    if prev is not None:
        starts.append(prev)

    def cost(x):
        c = x[:3]
        ax = ang2axis(x[3], x[4])
        s_ = sil(c, ax)
        if s_ is None:
            return 2.0
        if prev is not None and ax @ prev[1] < 0:  # keep the base -> lid direction continuous (Codex review: C's cam flipped it mid-hold)
            return 2.0
        m = s_[0]
        inter = (m & blob & known).sum()
        uni = ((m | blob) & known).sum()
        j = 1 - inter / max(uni, 1)
        if prev is not None:
            j += 4.0 * min(np.sum((c - prev[0]) ** 2), 0.02)
        return j

    best = None
    for c0, ax0 in starts:
        t0, p0 = axis2ang(ax0)
        x0 = np.r_[c0, t0, p0]
        r = minimize(cost, x0, method="Nelder-Mead", options=dict(maxiter=600, xatol=1e-4, fatol=1e-5,
                     initial_simplex=np.vstack([x0, x0 + np.diag([0.03, 0.03, 0.08, 0.2, 0.2])])))
        if best is None or r.fun < best.fun:
            best = r
    c, ax = best.x[:3], ang2axis(best.x[3], best.x[4])
    m, hull = sil(c, ax)
    IOU[f] = (m & blob & known).sum() / max(((m | blob) & known).sum(), 1)
    BC[f], BA[f] = c, ax
    prev = (c, ax)
    # hands in the bottle frame (x towards the wrist: fixes the unobservable spin per hand)
    for h, s in enumerate(("left", "right")):
        if hc[s] is None:
            continue
        J = hc[s][0] - c
        w = J[0] - (J[0] @ ax) * ax
        if np.linalg.norm(w) < 1e-6:
            continue
        x_ = w / np.linalg.norm(w)
        Rb = np.stack([x_, np.cross(ax, x_), ax], 1)
        KPO[f, h] = J @ Rb
    if a.overlay:
        if vw is None:
            vw = cv2.VideoWriter(a.overlay, cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
        ov = img.copy()
        ov[blob] = (0.5 * ov[blob] + [0, 90, 0]).astype(np.uint8)
        cv2.polylines(ov, [hull.astype(np.int32)], True, (0, 255, 255), 2)
        axp = proj(np.stack([c - HZ * ax, c + HZ * ax])).astype(int)
        cv2.line(ov, tuple(axp[0]), tuple(axp[1]), (0, 255, 255), 1)
        for s, col in (("left", (255, 120, 0)), ("right", (0, 0, 255))):
            if hc[s] is None:
                continue
            p = proj(hc[s][0]).astype(int)
            for ch in ([0, 1, 2, 3, 4], [0, 5, 6, 7, 8, 9], [0, 10, 11, 12, 13, 14], [0, 15, 16, 17, 18, 19], [0, 20, 21, 22, 23, 24]):
                cv2.polylines(ov, [p[ch]], False, col, 3 if ch[1] == 1 else 1)
            cv2.circle(ov, tuple(p[4]), 5, col, -1)
        cv2.putText(ov, f"Ego{a.cam} take frame {f}  IoU {IOU[f]:.2f}  depth {c[2]:.2f} m", (8, 20), 0, 0.5, (255, 255, 255), 1)
        vw.write(ov)
    if f % 10 == 0:
        print(f"f{f}: bottle depth {c[2]:.2f} m IoU {IOU[f]:.2f}", flush=True)
if vw is not None:
    vw.release()
out = a.out or os.path.join(HERE, "takes_v2", a.take, f"ego_hand_object_{a.cam}.npz")
np.savez(out, bottle_c=BC, bottle_axis=BA, iou=IOU, hand_kp_obj=KPO, frames=np.arange(N), ego_frames=ego_frames, exo_frames=hf["exo_frames"],
         axis_note="base->lid sign: continuous within a fitted span, chosen by silhouette at a span's start (not verified against a lid cue)",
         order="hand [L, R] x SOMA-25 joints; bottle frame: origin centre, z axis, x towards that hand's wrist")
print("wrote", out)
