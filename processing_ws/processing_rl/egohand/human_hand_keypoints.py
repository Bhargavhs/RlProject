"""World-frame human hand keypoints per take, for interaction-mesh retargeting (2026-11-16).

Per actor (C, H) and hand (L, R), on the exo timeline: 11 keypoints [wrist, thumb base (CMC), index/middle/ring/pinky MCP,
thumb/index/middle/ring/pinky tips], human scale, world frame (same as the SMPL-X export).
  * Placement and palm orientation: the SMPL-X joints (MaMMA). Its finger articulation is close to the mean hand.
  * Finger shape: EgoHand (SOMA-25) where the own-hand confidence (takes_v2 hand_conf) is high. The EgoHand hand is
    expressed in its palm frame (wrist -> middle MCP, index MCP -> pinky MCP), scaled to the SMPL-X hand
    (wrist -> middle MCP length) and placed in the SMPL-X palm frame. Blended with the SMPL-X keypoints by the confidence.

  python human_hand_keypoints.py --take take_03 [--hands takes_v2] -> takes_v2/<take>/human_hand_kp.npz
"""
import argparse
import json
import os

import numpy as np

from egohand_to_inspire import Q_HI, Q_LO, to_q

HERE = os.path.dirname(os.path.abspath(__file__))
P_RL = os.path.dirname(HERE)
SMPLX = {0: [20, 37, 25, 28, 34, 31, 66, 67, 68, 69, 70], 1: [21, 52, 40, 43, 49, 46, 71, 72, 73, 74, 75]}  # L, R
SOMA = [0, 1, 6, 11, 16, 21, 4, 9, 14, 19, 24]
# SMPL-X hand joints in SOMA-25 layout (wrist; thumb CMC, MCP, IP, tip; per long finger: metacarpal base, MCP, PIP, DIP, tip).
# SMPL-X has no metacarpal bases: the wrist stands in (the MCP bend is then measured from the wrist -> MCP line).
SX25 = {0: [20, 37, 38, 39, 66, 20, 25, 26, 27, 67, 20, 28, 29, 30, 68, 20, 34, 35, 36, 69, 20, 31, 32, 33, 70],
        1: [21, 52, 53, 54, 71, 21, 40, 41, 42, 72, 21, 43, 44, 45, 73, 21, 49, 50, 51, 74, 21, 46, 47, 48, 75]}
# palm frame landmarks (indices into the 11): wrist 0, index MCP 2, middle MCP 3, pinky MCP 5


def palm_frame(k):
    """k (..., 11, 3) -> origin (..., 3), R (..., 3, 3) columns x (to middle MCP), y (index side), z."""
    o = k[..., 0, :]
    x = k[..., 3, :] - o
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    y = k[..., 2, :] - k[..., 5, :]
    y -= (y * x).sum(-1, keepdims=True) * x
    y /= np.linalg.norm(y, axis=-1, keepdims=True)
    return o, np.stack([x, y, np.cross(x, y)], -1)


ap = argparse.ArgumentParser()
ap.add_argument("--take", default="take_03")
ap.add_argument("--hands", default=os.path.join(HERE, "takes_v2"))
ap.add_argument("--conf_min", type=float, default=0.3)
a = ap.parse_args()
ex = np.load(os.path.join(P_RL, "export", "hand_over_test", f"{a.take}.npz"), allow_pickle=True)
J = ex["joints"]  # (2, N, 127, 3)
N = J.shape[1]
KP = np.zeros((2, 2, N, 11, 3), np.float32)
QB = np.zeros((2, N, 12), np.float32)  # Inspire targets of the blended hand (per actor, L then R)
QS = np.zeros((2, N, 12), np.float32)  # SMPL-X only
CF = np.zeros((2, 2, N), np.float32)
stats = {}
for k, cam in enumerate(("EgoCam_C", "EgoCam_H")):
    hf = np.load(os.path.join(a.hands, a.take, f"hand_{cam}.npz"))
    for h, side in enumerate(("left", "right")):
        sm = J[k][:, SMPLX[h]]  # (N, 11, 3)
        R = np.load(os.path.join(HERE, "out", cam, f"{side}_results.npz"))
        lut = {int(f): i for i, f in enumerate(R["frame_names"])}
        out = sm.copy()
        conf = hf["hand_conf"][:, h].astype(np.float64)
        used = 0
        for n in range(N):
            ef = int(hf["ego_frames"][n])
            c = conf[n] if conf[n] >= a.conf_min else 0.0
            if c <= 0 or ef not in lut:
                continue
            eg = R["joints"][lut[ef]][SOMA].astype(np.float64)
            oe, Re = palm_frame(eg)
            os_, Rs = palm_frame(sm[n])
            sc = np.linalg.norm(sm[n, 3] - sm[n, 0]) / max(np.linalg.norm(eg[3] - eg[0]), 1e-6)
            loc = (eg - oe) @ Re  # ego palm-frame coordinates
            w = os_ + sc * loc @ Rs.T
            out[n] = c * w + (1 - c) * sm[n]
            CF[k, h, n] = c
            used += 1
        KP[k, h] = out
        # finger targets (the user's rule, 2026-11-16): EgoHand where detected, blended into the SMPL-X (MaMMA) hand
        j25 = J[k][:, SX25[h]].astype(np.float64)
        for b in (5, 10, 15, 20):  # synthetic metacarpal bases a quarter of the way wrist -> MCP (thumb yaw needs the palm plane)
            j25[:, b] = j25[:, 0] + 0.25 * (j25[:, b + 1] - j25[:, 0])
        q_sx, _ = to_q(j25, side == "left")
        q_eg = hf["hand_q"][:, 6 * h : 6 * h + 6].astype(np.float64)
        cb = CF[k, h][:, None]
        QS[k, :, 6 * h : 6 * h + 6] = np.clip(q_sx, Q_LO, Q_HI)
        QB[k, :, 6 * h : 6 * h + 6] = np.clip(cb * q_eg + (1 - cb) * q_sx, Q_LO, Q_HI)
        stats[f"{cam[-1]}{side[0].upper()}"] = used
od = os.path.join(a.hands, a.take)
np.savez(os.path.join(od, "human_hand_kp.npz"), kp=KP, conf=CF, hand_q_blend=QB, hand_q_smplx=QS, exo_frames=ex["exo_frames"],
         order="actor [C,H] x hand [L,R] x frame x [wrist, thumb CMC, index/middle/ring/pinky MCP, thumb..pinky tips]")
print("EgoHand finger shape used on frames:", json.dumps(stats), "of", N)
for k in range(2):
    for h in range(2):
        print(f"{'CH'[k]}{'LR'[h]}: closure (mean 4 fingers) SMPL-X {QS[k, :, 6 * h + 2:6 * h + 6].mean():.2f}, blended {QB[k, :, 6 * h + 2:6 * h + 6].mean():.2f}; "
              f"thumb yaw SMPL-X {QS[k, :, 6 * h].mean():.2f} blended {QB[k, :, 6 * h].mean():.2f}")
