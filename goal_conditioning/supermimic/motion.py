"""Reference motion library: LAFAN1 G1 retargets resampled to 50 Hz, with FK of tracked bodies."""

from __future__ import annotations

import glob
import os

import numpy as np
import torch

from .dimensions import DEX, NUM_HJ
from .kinematics import G1Kinematics
from .robot import hand_act_default_list
from .rotations import mat_to_6d, quat_slerp, quat_to_mat, so3_log, yaw_mat

CONTROL_DT = 0.02
BIN_FRAMES = 50  # 1 s bins for return-based reset sampling


# SM_GOAL_FINAL (2026-12-06, goal-conditioned handover): every goal frame also carries the clip's final object position
# (the set-down goal) relative to the current reference root, so the policy sees the goal from the start, not 0.2 s ahead.
GOAL_FINAL = os.environ.get("SM_GOAL_FINAL", "0") == "1"

def load_csv_clip(f: str, src_fps: float = 30.0) -> dict:
    """LAFAN1 G1 retarget CSV (30 fps: root pos, root quat xyzw, 29 joints) resampled to 50 Hz."""
    raw = torch.tensor(np.loadtxt(f, delimiter=","), dtype=torch.float32)
    p, q_xyzw, j = raw[:, :3], raw[:, 3:7], raw[:, 7:36]
    quat = torch.cat((q_xyzw[:, 3:4], q_xyzw[:, :3]), -1)
    T_src = raw.shape[0]
    dur = (T_src - 1) / src_fps
    n = int(np.floor(dur / CONTROL_DT)) + 1
    t = torch.arange(n, dtype=torch.float32) * CONTROL_DT * src_fps
    i0 = torch.clamp(t.floor().long(), max=T_src - 2)
    a = (t - i0.float()).clamp(0, 1)
    p = p[i0] * (1 - a[:, None]) + p[i0 + 1] * a[:, None]
    j = j[i0] * (1 - a[:, None]) + j[i0 + 1] * a[:, None]
    quat = quat_slerp(quat[i0], quat[i0 + 1], a)
    return {"name": os.path.splitext(os.path.basename(f))[0], "p": p, "quat": quat, "j": j}


def load_npz_clip(f: str) -> dict:
    """mjlab tracking clip (humanoid-mimic ``dataset/tracking/*.npz``), already 50 Hz.

    Root = body 0 (pelvis), quaternions wxyz, joints in the same (Unitree SDK) order as G1_JOINT_NAMES.
    Optional box reference: ``box_pos_w``, ``box_quat_w`` (wxyz), ``grasp_frame``.
    """
    d = np.load(f)
    fps = int(np.asarray(d["fps"]).reshape(-1)[0]) if "fps" in d.files else 50
    assert abs(1.0 / fps - CONTROL_DT) < 1e-9, f"{f}: {fps} fps, expected {1 / CONTROL_DT:.0f}"
    t = lambda k: torch.tensor(d[k], dtype=torch.float32)  # noqa: E731
    clip = {"name": os.path.splitext(os.path.basename(f))[0], "p": t("body_pos_w")[:, 0], "quat": t("body_quat_w")[:, 0],
            "j": t("joint_pos")}  # fmt: skip
    if "box_pos_w" in d.files:
        clip["box_p"], clip["box_quat"] = t("box_pos_w"), t("box_quat_w")
        clip["grasp_frame"] = int(d["grasp_frame"]) if "grasp_frame" in d.files else -1
        clip["box_half_extents"] = tuple(float(x) for x in d["box_half_extents"])
        clip["box_mass"] = float(d["box_mass_kg"]) if "box_mass_kg" in d.files else 1.5
        # generic object (handover format): shape 'box' (dims = half-extents) or 'cylinder' (dims = radius, half height,
        # axis = object z); box_half_extents is then the cylinder's bounding box
        shape = str(d["object_shape"]) if "object_shape" in d.files else "box"
        clip["object_shape"] = shape
        if shape == "table":  # tools/table_ref_to_train.py: frame = tabletop centre, dims = tabletop half-extents (box SDF);
            # object_parts (K, 10) = [pos, quat wxyz, half-extents] of the whole table's boxes in that frame (simulator body)
            clip["object_parts"] = tuple(tuple(round(float(x), 6) for x in row) for row in np.asarray(d["object_parts"]).reshape(-1, 10))
        if "object_dims" in d.files:
            dims = tuple(float(x) for x in np.asarray(d["object_dims"]).reshape(-1))
            clip["object_dims"] = dims
            clip["box_half_extents"] = (dims[0], dims[0], dims[1]) if shape == "cylinder" else dims
        else:
            clip["object_dims"] = clip["box_half_extents"]
        if "object_mass_kg" in d.files:
            clip["box_mass"] = float(d["object_mass_kg"])
        n = clip["p"].shape[0]
        clip["static_boxes"] = t("static_boxes").reshape(-1, 10) if "static_boxes" in d.files else torch.zeros(0, 10)
        clip["box_rest"] = torch.tensor(d["box_rest"], dtype=torch.bool) if "box_rest" in d.files else torch.zeros(n, dtype=torch.bool)
        # task-goal clips (tools/make_goal_variants.py --no_ik, 2026-12-07): box_pos_w is the start -> goal path the rewards use,
        # box_pos_demo the demo's own path (policy inputs, hand-to-object relations); absent: the same path
        clip["box_p_demo"] = t("box_pos_demo") if "box_pos_demo" in d.files else clip["box_p"]
        # frames from which the policy's goal frames show the PLANNED object path (start -> goal) instead of the demo's
        clip["goal_phase"] = torch.tensor(d["goal_phase"], dtype=torch.bool) if "goal_phase" in d.files else torch.zeros(n, dtype=torch.bool)
    n = clip["p"].shape[0]
    # dexterous hands: actuated Inspire finger targets (N, 12) and per-hand confidence (N, 2); per-hand contact weight (N, 2)
    if "hand_q" in d.files:
        clip["hand_q"], clip["hand_conf"] = t("hand_q"), (t("hand_conf") if "hand_conf" in d.files else torch.ones(n, 2))
        if DEX:  # an Inspire (12) reference must not be fed to Dex3 (14) silently, nor the reverse
            assert clip["hand_q"].shape[-1] == NUM_HJ, f"{f}: hand_q has {clip['hand_q'].shape[-1]} finger joints, SM_HAND expects {NUM_HJ}"
    clip["hand_weight"] = t("hand_weight") if "hand_weight" in d.files else torch.zeros(n, 2)
    # hand weight with approach / retreat ramps for object-relative wrist targets (absent: hand_weight)
    clip["rel_weight"] = t("rel_weight") if "rel_weight" in d.files else clip["hand_weight"]
    # grasp-specific closing default on holds (multi.finger_bias): per actuated finger joint, rad past the reference closure
    # (12,) or per frame (N, 12); absent: the global SM_FINGER_MARGIN on the flexion joints
    if "hold_close" in d.files:
        hc = t("hold_close")
        clip["hold_close"] = hc.expand(n, -1).clone() if hc.dim() == 1 else hc
    return clip


class MotionLib:
    def __init__(self, files: list[str] | None, kin: G1Kinematics, device: str, src_fps: float = 30.0, clips: list[dict] | None = None,
                 multi_object: bool = False):
        """multi_object: clips may carry different boxes (N-agent multi-task library, supermimic/multi.py, which keeps
        the per-take object table); ``box_half_extents`` / ``box_mass`` are then those of the first clip only."""
        self.device = device
        if clips is None:
            clips = [load_csv_clip(f, src_fps) for f in files]
        self.names = [c["name"] for c in clips]
        ps, qs, js = [c["p"] for c in clips], [c["quat"] for c in clips], [c["j"] for c in clips]
        if DEX:  # q = 29 body joints | 12 actuated finger joints (preshape, confidence 0 where a clip has no hand_q)
            pre = torch.tensor(hand_act_default_list(), dtype=torch.float32)
            js = [torch.cat((c["j"], c["hand_q"] if "hand_q" in c else pre.expand(c["j"].shape[0], -1)), -1) for c in clips]
            self.hand_conf = torch.cat([c["hand_conf"] if "hand_q" in c else torch.zeros(c["j"].shape[0], 2) for c in clips]).to(device)
        self.hand_weight = torch.cat([c.get("hand_weight", torch.zeros(c["j"].shape[0], 2)) for c in clips]).to(device)
        self.rel_weight = torch.cat([c.get("rel_weight", c.get("hand_weight", torch.zeros(c["j"].shape[0], 2))) for c in clips]).to(device)
        # per-frame closing margins (N_frames, 12); NaN where a clip has none (finger_bias then uses SM_FINGER_MARGIN)
        self.hold_close = (torch.cat([c["hold_close"] if "hold_close" in c else torch.full((c["j"].shape[0], NUM_HJ), float("nan")) for c in clips]).to(device)
                           if any("hold_close" in c for c in clips) else None)
        lens = [int(c["p"].shape[0]) for c in clips]
        self.has_box = all("box_p" in c for c in clips)
        self.clip_len = torch.tensor(lens, device=device)
        self.clip_start = torch.cumsum(torch.cat((torch.zeros(1, dtype=torch.long), torch.tensor(lens[:-1], dtype=torch.long))), 0).to(device)  # dtype: one clip gives an empty (float) tensor
        self.clip_end = self.clip_start + self.clip_len - 1  # last valid frame (inclusive)
        self.num_frames = int(sum(lens))
        self.clip_id = torch.cat([torch.full((n,), i, dtype=torch.long) for i, n in enumerate(lens)]).to(device)

        root_p, root_R, root_v, root_w, jq, jqd = [], [], [], [], [], []
        for p, quat, j in zip(ps, qs, js):
            R = quat_to_mat(quat)
            v = _gradient(p, CONTROL_DT)
            qd = _gradient(j, CONTROL_DT)
            # angular velocity (world) by central differences of rotations
            w = torch.zeros_like(p)
            w[1:-1] = so3_log(R[2:] @ R[:-2].transpose(-1, -2)) / (2 * CONTROL_DT)
            w[0] = so3_log(R[1] @ R[0].T) / CONTROL_DT
            w[-1] = so3_log(R[-1] @ R[-2].T) / CONTROL_DT
            root_p.append(p), root_R.append(R), root_v.append(v), root_w.append(w), jq.append(j), jqd.append(qd)
        cat = lambda xs: torch.cat(xs).to(device)  # noqa: E731
        self.root_p, self.root_R, self.root_v, self.root_w = cat(root_p), cat(root_R), cat(root_v), cat(root_w)
        self.q, self.qd = cat(jq), cat(jqd)
        if self.has_box:
            # box reference (world): positions, rotations, finite-difference velocities, grasp frame per clip
            self.box_p = cat([c["box_p"] for c in clips])
            self.box_p_demo = cat([c.get("box_p_demo", c["box_p"]) for c in clips])
            self.goal_phase = cat([c.get("goal_phase", torch.zeros(c["box_p"].shape[0], dtype=torch.bool)) for c in clips])
            self.box_R = cat([quat_to_mat(c["box_quat"]) for c in clips])
            bv, bw = [], []
            for c in clips:
                Rb = quat_to_mat(c["box_quat"])
                bv.append(_gradient(c["box_p"], CONTROL_DT))
                w = torch.zeros_like(c["box_p"])
                w[1:-1] = so3_log(Rb[2:] @ Rb[:-2].transpose(-1, -2)) / (2 * CONTROL_DT)
                w[0] = so3_log(Rb[1] @ Rb[0].T) / CONTROL_DT
                w[-1] = so3_log(Rb[-1] @ Rb[-2].T) / CONTROL_DT
                bw.append(w)
            self.box_v, self.box_w = cat(bv), cat(bw)
            # cylinders: orientation tracked up to the spin about the object z axis
            self.obj_axis_sym = cat([torch.full((c["box_p"].shape[0],), c.get("object_shape", "box") == "cylinder") for c in clips])
            self.obj_half = cat([torch.tensor(c["box_half_extents"], dtype=torch.float32).expand(c["box_p"].shape[0], 3) for c in clips])
            self.box_rest = cat([c.get("box_rest", torch.zeros(c["box_p"].shape[0], dtype=torch.bool)) for c in clips])
            # absolute grasp frame per clip (-1: never held); frames >= grasp start with the box in hand
            self.grasp_frame = torch.tensor([c["grasp_frame"] + int(s) if c["grasp_frame"] >= 0 else 10**9
                                             for c, s in zip(clips, torch.cumsum(torch.tensor([0] + lens[:-1]), 0))], device=device)  # fmt: skip
            self.box_half_extents = clips[0]["box_half_extents"]
            self.box_mass = clips[0].get("box_mass", 1.5)
            assert multi_object or all(c["box_half_extents"] == self.box_half_extents for c in clips), "one box size per motion library"
        with torch.no_grad():
            bp, bR, bv, bw = [], [], [], []
            for s in range(0, self.num_frames, 65536):
                e = min(s + 65536, self.num_frames)
                out = kin.forward(self.root_p[s:e], self.root_R[s:e], self.root_v[s:e], self.root_w[s:e], self.q[s:e], self.qd[s:e])
                bp.append(out[0]), bR.append(out[1]), bv.append(out[2]), bw.append(out[3])
            self.body_p, self.body_R, self.body_v, self.body_w = torch.cat(bp), torch.cat(bR), torch.cat(bv), torch.cat(bw)
        # per-frame static goal parts: q, qd, root velocities in the root frame
        Rt = self.root_R.transpose(-1, -2)
        self.root_v_local = (Rt @ self.root_v.unsqueeze(-1)).squeeze(-1)
        self.root_w_local = (Rt @ self.root_w.unsqueeze(-1)).squeeze(-1)
        self.root_gz = self.root_R[:, 2, 2]  # -(projected gravity z) of the reference root: g_b = R^T (0,0,-1)
        # 1 s bins
        bin_clip, bin_start = [], []
        for c in range(len(lens)):
            nb = int(np.ceil(lens[c] / BIN_FRAMES))
            for b in range(nb):
                bin_clip.append(c)
                bin_start.append(int(self.clip_start[c]) + b * BIN_FRAMES)
        self.bin_clip = torch.tensor(bin_clip, device=device)
        self.bin_start = torch.tensor(bin_start, device=device)
        self.num_bins = len(bin_start)
        self.frame_bin = torch.zeros(self.num_frames, dtype=torch.long, device=device)
        for b in range(self.num_bins):
            c = bin_clip[b]
            s = bin_start[b]
            e = min(s + BIN_FRAMES, int(self.clip_end[c]) + 1)
            self.frame_bin[s:e] = b

    @staticmethod
    def from_dir(path: str, kin: G1Kinematics, device: str) -> MotionLib:
        files = sorted(glob.glob(os.path.join(path, "*.csv")))
        return MotionLib(files, kin, device)

    @staticmethod
    def from_path(path: str, kin: G1Kinematics, device: str) -> MotionLib:
        """A directory of LAFAN1 CSVs, or one / a directory of mjlab tracking ``.npz`` clips."""
        if path.endswith(".npz"):
            return MotionLib(None, kin, device, clips=[load_npz_clip(path)])
        npz = sorted(glob.glob(os.path.join(path, "*.npz")))
        if npz:
            return MotionLib(None, kin, device, clips=[load_npz_clip(f) for f in npz])
        return MotionLib.from_dir(path, kin, device)

    def future_frames(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """Frames f+1..f+K clamped to the clip's last frame, shape (B, K)."""
        end = self.clip_end[self.clip_id[f]]
        fut = f.unsqueeze(-1) + torch.arange(1, K + 1, device=f.device)
        return torch.minimum(fut, end.unsqueeze(-1))

    def goal(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """K future reference frames, holding the final pose with zero velocity beyond the clip."""
        fut = self.future_frames(f, K)  # (B,K)
        requested = f.unsqueeze(-1) + torch.arange(1, K + 1, device=f.device)
        recorded = (requested <= self.clip_end[self.clip_id[f]].unsqueeze(-1)).unsqueeze(-1)
        # Keep the recorded last-frame velocity; only the synthetic held-pose
        # extension is stationary. Do not change velocities in ref_state/rewards.
        v = torch.where(recorded, self.root_v_local[fut], 0.0)
        w = torch.where(recorded, self.root_w_local[fut], 0.0)
        qd = torch.where(recorded, self.qd[fut], 0.0)
        H = yaw_mat(self.root_R[f])  # (B,3,3)
        Ht = H.transpose(-1, -2).unsqueeze(1)
        dp = (Ht @ (self.root_p[fut] - self.root_p[f].unsqueeze(1)).unsqueeze(-1)).squeeze(-1)
        rot = mat_to_6d(Ht @ self.root_R[fut])
        parts = [dp, rot, v, w, self.q[fut], qd * 0.1]
        if self.has_box:
            # box reference relative to the current reference root heading frame (state-independent)
            bfut = torch.where(self.goal_phase[fut].unsqueeze(-1), self.box_p[fut], self.box_p_demo[fut])
            parts += [(Ht @ (bfut - self.root_p[f].unsqueeze(1)).unsqueeze(-1)).squeeze(-1), mat_to_6d(Ht @ self.box_R[fut])]
        if DEX:  # per-hand confidence of the finger targets
            parts.append(self.hand_conf[fut])
        if GOAL_FINAL and self.has_box:  # the clip's final object position (set-down goal) in the current reference heading frame
            fin = self.box_p[self.clip_end[self.clip_id[f]]]
            parts.append((Ht @ (fin - self.root_p[f]).unsqueeze(1).unsqueeze(-1)).squeeze(-1).expand(-1, K, -1))
        feats = torch.cat(parts, -1)  # (B,K,73[+9]) (DEX: 15 + 2*41 [+9] + 2)
        return feats.reshape(f.shape[0], -1)

    @property
    def goal_frame_dim(self) -> int:
        return 15 + 2 * self.q.shape[-1] + (9 if self.has_box else 0) + (2 if DEX else 0) + (3 if GOAL_FINAL and self.has_box else 0)

    def ref_state(self, f: torch.Tensor):
        return self.root_p[f], self.root_R[f], self.root_v[f], self.root_w[f], self.q[f], self.qd[f]


def _gradient(x: torch.Tensor, dt: float) -> torch.Tensor:
    g = torch.zeros_like(x)
    g[1:-1] = (x[2:] - x[:-2]) / (2 * dt)
    g[0] = (x[1] - x[0]) / dt
    g[-1] = (x[-1] - x[-2]) / dt
    return g
