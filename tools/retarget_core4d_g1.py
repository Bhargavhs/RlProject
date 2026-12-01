"""Retarget a converted CORE4D sequence (tools/core4d_to_gmr.py) to two Unitree G1s with GMR.

Run inside GMR's environment, from the GMR repo root (it needs assets/body_models/smplx/SMPLX_NEUTRAL.pkl):
  cd GMR && uv run python ../tools/retarget_core4d_g1.py --seq_dir ../data/core4d_gmr/20231020_037

Both people are retargeted with the SAME human height, so GMR scales both roots (and therefore their
spacing) by the same factor about the box-centred origin; the box path is scaled by that factor too,
keeping its size and its resting height (the box stays on the floor at the start).

Writes <seq_dir>/g1_pair.npz (15 fps, wxyz quaternions):
  robot{1,2}_root_pos (T,3), robot{1,2}_root_quat (T,4), robot{1,2}_dof_pos (T,29),
  box_pos_w (T,3), box_quat_w (T,4), box_half_extents (3,), fps, root_scale
"""

import argparse
import os
import pathlib

import numpy as np

from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting.utils.smpl import get_smplx_data_offline_fast, load_smplx_file

GMR_ROOT = pathlib.Path.cwd()
SMPLX_FOLDER = GMR_ROOT / "assets" / "body_models"


def retarget_person(path: str, height: float):
    smplx_data, body_model, smplx_output, _ = load_smplx_file(path, SMPLX_FOLDER)
    fps = float(smplx_data["mocap_frame_rate"])
    # tgt_fps == src_fps: GMR keeps every frame and reports the true rate (tgt_fps > src_fps would mislabel it)
    frames, aligned_fps = get_smplx_data_offline_fast(smplx_data, body_model, smplx_output, tgt_fps=fps)
    assert abs(aligned_fps - fps) < 1e-6, (aligned_fps, fps)
    gmr = GMR(actual_human_height=height, src_human="smplx", tgt_robot="unitree_g1")
    q = np.stack([gmr.retarget(f) for f in frames])  # (T, 7 + 29): root pos, root quat wxyz, joints
    root_scale = gmr.human_scale_table[gmr.human_root_name]
    return q, fps, root_scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq_dir", required=True)
    ap.add_argument("--height", type=float, default=1.70, help="human height used for both people (m)")
    args = ap.parse_args()

    out = {}
    scales = []
    for k in (1, 2):
        q, fps, s = retarget_person(os.path.join(args.seq_dir, f"person{k}.npz"), args.height)
        out[f"robot{k}_root_pos"] = q[:, :3].astype(np.float32)
        out[f"robot{k}_root_quat"] = q[:, 3:7].astype(np.float32)
        out[f"robot{k}_dof_pos"] = q[:, 7:].astype(np.float32)
        scales.append(s)
    assert abs(scales[0] - scales[1]) < 1e-9
    s = scales[0]

    b = np.load(os.path.join(args.seq_dir, "box.npz"))
    p = b["box_pos_w"].astype(np.float64)
    z_rest = p[0, 2]
    box_p = np.stack((s * p[:, 0], s * p[:, 1], z_rest + s * (p[:, 2] - z_rest)), -1)
    out.update(
        box_pos_w=box_p.astype(np.float32),
        box_quat_w=b["box_quat_w"],
        box_half_extents=b["box_half_extents"],
        fps=np.array(fps),
        root_scale=np.array(s),
    )
    path = os.path.join(args.seq_dir, "g1_pair.npz")
    np.savez(path, **out)
    T = len(box_p)
    print(f"saved {path}: {T} frames at {fps} fps, root scale {s:.3f}, "
          f"robot gap {np.linalg.norm(out['robot1_root_pos'][0] - out['robot2_root_pos'][0]):.2f} m, "
          f"box z {box_p[:, 2].min():.2f}->{box_p[:, 2].max():.2f} m")


if __name__ == "__main__":
    main()
