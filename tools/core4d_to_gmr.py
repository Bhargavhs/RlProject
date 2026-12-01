"""Convert a CORE4D-Real sequence into GMR's SMPL-X input format (AMASS-style npz), Z-up.

For each sequence writes:
  <out>/<date>_<seq>/person1.npz, person2.npz   AMASS-style SMPL-X (pose_body, root_orient, trans, betas[16],
                                                gender, mocap_frame_rate) -- the input of GMR's load_smplx_file
  <out>/<date>_<seq>/box.npz                    box_pos_w (T,3), box_quat_w (T,4, wxyz), box_half_extents (3,),
                                                fps, obj_name, origin_shift (3,)

Frames: CORE4D is Y-up; this rotates by +90 deg about x (y -> z) and shifts the world so the box's
initial position is the xy origin (GMR scales root positions about the world origin, so the two people
and the box must share an origin near the interaction). Heights are left as recorded (floor ~ z = 0).

Usage:
  python tools/core4d_to_gmr.py --core4d data/core4d --seq 20231020/037 [--seq ...] --out data/core4d_gmr
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from scipy.spatial.transform import Rotation as R

FPS = 15.0  # CORE4D-Real motions: 90 Hz mocap, every 6th frame (aligned_frame_ids.txt)
Y_UP_TO_Z_UP = R.from_euler("x", 90, degrees=True)


def box_half_extents(obj_path: str) -> np.ndarray:
    V = np.array([l.split()[1:4] for l in open(obj_path) if l.startswith("v ")], dtype=np.float64)
    center = (V.max(0) + V.min(0)) / 2
    assert np.abs(center).max() < 5e-3, f"{obj_path}: mesh not centred ({center})"
    return (V.max(0) - V.min(0)) / 2


def convert_person(path: str, shift: np.ndarray) -> dict:
    m = np.load(path, allow_pickle=True)["arr_0"].item()
    transl = m["transl"].astype(np.float64)
    # pelvis rest offset J0 (SMPL rotates the root about the pelvis joint, not the origin)
    J0 = m["joints"][0, 0].astype(np.float64) - transl[0]
    pelvis = transl + J0
    pelvis_z = Y_UP_TO_Z_UP.apply(pelvis) - shift
    orient_z = (Y_UP_TO_Z_UP * R.from_rotvec(m["global_orient"].astype(np.float64))).as_rotvec()
    betas = np.zeros(16, dtype=np.float32)
    betas[:10] = m["betas"][0]
    return {
        "pose_body": m["body_pose"].reshape(len(transl), 63).astype(np.float32),
        "root_orient": orient_z.astype(np.float32),
        "trans": (pelvis_z - J0).astype(np.float32),
        "betas": betas,
        "gender": np.array("neutral"),
        "mocap_frame_rate": np.array(FPS),
        # CORE4D hands are 12-D PCA (not used by GMR's body retargeting; kept for the finger retarget)
        "left_hand_pca": m["left_hand_pose"].astype(np.float32),
        "right_hand_pca": m["right_hand_pose"].astype(np.float32),
        "pelvis_check": pelvis_z.astype(np.float32),  # expected pelvis world position, for validation
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core4d", required=True, help="CORE4D-Real root (with human_object_motions/, object_models/)")
    ap.add_argument("--seq", action="append", required=True, help="sequence id, e.g. 20231020/037")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    for seq in args.seq:
        d = os.path.join(args.core4d, "human_object_motions", seq)
        meta = json.load(open(os.path.join(d, "object_metadata.json")))
        cat = meta["obj_model_path"].split("/")[-3]
        obj = os.path.join(args.core4d, "object_models", cat, os.path.basename(meta["obj_model_path"]))
        T = np.load(os.path.join(d, "smooth_objposes.npy"))  # (N,4,4) Y-up, mesh centre -> world
        box_p = Y_UP_TO_Z_UP.apply(T[:, :3, 3])
        box_R = Y_UP_TO_Z_UP * R.from_matrix(T[:, :3, :3])
        shift = np.array([box_p[0, 0], box_p[0, 1], 0.0])

        o = os.path.join(args.out, seq.replace("/", "_"))
        os.makedirs(o, exist_ok=True)
        lens = []
        for k in (1, 2):
            p = convert_person(os.path.join(d, f"person{k}_poses.npz"), shift)
            np.savez(os.path.join(o, f"person{k}.npz"), **p)
            lens.append(len(p["trans"]))
        assert lens[0] == lens[1] == len(T), (lens, len(T))
        np.savez(
            os.path.join(o, "box.npz"),
            box_pos_w=(box_p - shift).astype(np.float32),
            box_quat_w=box_R.as_quat(scalar_first=True).astype(np.float32),
            box_half_extents=box_half_extents(obj).astype(np.float32),
            fps=np.array(FPS),
            obj_name=np.array(meta["obj_name"]),
            origin_shift=shift.astype(np.float32),
        )
        h = box_p[:, 2]
        print(f"{seq}: {len(T)} frames ({len(T) / FPS:.1f} s), box {meta['obj_name']} "
              f"z {h.min():.2f}->{h.max():.2f} m -> {o}")


if __name__ == "__main__":
    main()
