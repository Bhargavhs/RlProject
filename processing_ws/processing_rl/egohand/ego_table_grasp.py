"""Clamp descriptors per hand from ego_table_fit.py output (carry_table_test, 2026-11-17).

Fixes the top frame's ambiguities (a planar rectangle fit can't tell its two faces or its two long edges apart): z must
face the overhead camera (top surface up), and the NEAR edge (y = -HY) must be the long edge closer to the camera. Then, per hand, on frames where EgoHand sees it (hand_conf > --conf) and the
fit is good (IoU > --iou), the hand in the top frame (x along the near edge, y into the table, z up):
  palm normal (unit), finger direction (wrist -> middle MCP, unit), thumb tip (inward distance from the near edge, height
  above the top), wrist (outward distance, height), hand-plane tilt from palm-up.
SOMA-25: wrist 0; thumb 1-4 (tip 4); index 5-9 (MCP 6); middle 10-14 (MCP 11); ring 15-19; little 20-24 (MCP 21).
Palm normal: right hand -(x cross y), left hand +(x cross y), x = wrist -> middle MCP, y = little MCP -> index MCP.
Output <takes>/<take>/ego_clamp_<cam>.json (medians + p10/p90) and ego_clamp_<cam>.npz (per-frame descriptors).

  python ego_table_grasp.py --take take_05 --cam C
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
HX, HY = 0.426, 0.26
ap = argparse.ArgumentParser()
ap.add_argument("--take", default="take_05")
ap.add_argument("--cam", default="C")
ap.add_argument("--session", default="carry_table")
ap.add_argument("--conf", type=float, default=0.5)
ap.add_argument("--iou", type=float, default=0.9)
a = ap.parse_args()
d = np.load(os.path.join(HERE, a.session, "takes", a.take, f"ego_table_{a.cam}.npz"))
T, KP, iou, conf = d["T_cam_top"].copy(), d["hand_kp_top"].copy(), d["iou"], d["hand_conf"]
N = len(T)
Rz = np.diag([-1.0, -1.0, 1.0])
Rx = np.diag([1.0, -1.0, -1.0])
flipped = np.zeros(N, bool); zflip = np.zeros(N, bool)
for i in range(N):
    if np.isnan(T[i, 0, 0]):
        continue
    if T[i, :3, 2] @ (-T[i, :3, 3]) < 0:                     # the top's normal must face the (overhead) camera: z up
        T[i, :3, :3] = T[i, :3, :3] @ Rx
        KP[i] = KP[i] @ Rx
        zflip[i] = True
    near = T[i, :3, :3] @ [0, -HY, 0] + T[i, :3, 3]
    far = T[i, :3, :3] @ [0, HY, 0] + T[i, :3, 3]
    if np.linalg.norm(near) > np.linalg.norm(far):          # the "near" edge is the far one: rotate the frame 180 deg about z
        T[i, :3, :3] = T[i, :3, :3] @ Rz
        KP[i] = KP[i] @ Rz                                   # points in the top frame: p' = Rz^T p (Rz symmetric)
        flipped[i] = True
print(f"{a.cam}: z flipped on {zflip.sum()}/{N}, near edge flipped on {flipped.sum()}/{N} frames")


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


out, per = {}, {}
for h, side in enumerate(("left", "right")):
    ok = (conf[:, h] > a.conf) & (iou > a.iou) & ~np.isnan(KP[:, h, 0, 0])
    k = KP[:, h]
    x = unit(k[:, 11] - k[:, 0])
    y = k[:, 6] - k[:, 21]
    y = unit(y - (y * x).sum(-1, keepdims=True) * x)
    n = np.cross(x, y) * (1.0 if side == "left" else -1.0)
    tilt = np.degrees(np.arccos(np.clip(n[:, 2], -1, 1)))     # 0 = palm up
    th = k[:, 4]
    desc = dict(palm_normal=n, finger_dir=x, thumb_in=th[:, 1] + HY, thumb_h=th[:, 2], wrist_out=-(k[:, 0, 1] + HY), wrist_h=k[:, 0, 2],
                tilt_from_up=tilt, finger_elev=np.degrees(np.arcsin(np.clip(x[:, 2], -1, 1))),
                finger_vs_edge_normal=np.degrees(np.arctan2(x[:, 0], x[:, 1])), fingertips_h=k[:, [9, 14, 19, 24], 2].mean(-1),
                fingertips_in=k[:, [9, 14, 19, 24], 1].mean(-1) + HY, along_edge=k[:, 0, 0])
    per[side] = {kk: v for kk, v in desc.items()}
    per[side]["valid"] = ok
    if ok.sum() < 5:
        out[side] = dict(n_valid=int(ok.sum()))
        continue
    st = lambda v: [float(np.percentile(v[ok], q)) for q in (10, 50, 90)]  # noqa: E731
    nm = unit(np.median(n[ok], 0)); xm = unit(np.median(x[ok], 0))
    out[side] = dict(n_valid=int(ok.sum()), palm_normal_med=nm.tolist(), finger_dir_med=xm.tolist(),
                     **{kk + "_p10_50_90": st(v) for kk, v in desc.items() if v.ndim == 1})
    print(f"{a.cam} {side}: {ok.sum()} frames | palm tilt from up {np.round(st(tilt), 0)} deg | finger elevation "
          f"{np.round(st(desc['finger_elev']), 0)} deg, vs edge normal {np.round(st(desc['finger_vs_edge_normal']), 0)} deg | thumb tip "
          f"{np.round(100 * np.array(st(desc['thumb_in'])), 1)} cm in, {np.round(100 * np.array(st(desc['thumb_h'])), 1)} cm above top | "
          f"fingertips {np.round(100 * np.array(st(desc['fingertips_h'])), 1)} cm (height) | wrist {np.round(100 * np.array(st(desc['wrist_out'])), 1)} cm out, "
          f"{np.round(100 * np.array(st(desc['wrist_h'])), 1)} cm high")
base = os.path.join(HERE, a.session, "takes", a.take, f"ego_clamp_{a.cam}")
json.dump(out, open(base + ".json", "w"), indent=1)
np.savez(base + ".npz", T_cam_top=T, flipped=flipped, zflip=zflip, **{f"{s}_{k}": v for s, dd in per.items() for k, v in dd.items()})
print("wrote", base + ".json")
