"""Analytic MDP heads shared by the simulator and the world model (paper Appendix A).

State tuple ``S = (p, R, v, w, q, qd)``: pelvis position, rotation matrix, world linear/angular
velocity of the pelvis link frame, joint positions and velocities. With ``SM_BOX=1`` (HOI box lift)
the tuple continues with the box ``(bp, bR, bv, bw)``: position, rotation, world lin/ang velocity.
"""

from __future__ import annotations

import os

from dataclasses import dataclass

import torch

from .robot import HAND_ACT_HI, HAND_ACT_LO, HAND_ACTION_SCALE, HAND_CLOSE_SIGN, hand_act_default_list
from .dimensions import BOX_STATE_DIM, DEX, HAS_BOX, HAS_DUO, NQ, NS, NUM_HJ, NUM_TIPS, ROBOT_STATE_DIM, STATE_DIM, XI_DIM
from .kinematics import G1Kinematics
from .motion import CONTROL_DT, MotionLib
from .rotations import mat_to_6d, quat_to_mat, mat_to_quat, rot_angle_sq, yaw_mat

BOX_OBS_DIM = 9 if HAS_BOX else 0  # box position (3) and rot6d (6) in the pelvis frame
# SM_GLOBAL_OBS (2026-11-17, table carry: the group's xy drift grew ~10% of the carried distance, 7-17 cm, in either direction):
# the goal frames are relative to the REFERENCE root and the body reward is re-anchored to the robot's root, so the policy never
# observed how far it was from where the reference is. Adds, in the pelvis frame: the reference root position relative to the
# robot (3) and, with a box, the reference box position relative to the robot (3) (with the observed actual box: the box error).
GLOBAL_OBS = os.environ.get("SM_GLOBAL_OBS", "0") == "1"
GLOBAL_OBS_DIM = (3 + (3 if HAS_BOX else 0)) if GLOBAL_OBS else 0
# NQ = 29 body joints (+ 12 actuated finger joints with SM_DEX): joint positions / velocities / actions
OBS_DIM = NQ + NQ + 3 + 3 + NQ + 6 + BOX_OBS_DIM + GLOBAL_OBS_DIM
NUM_J = NQ
# palm points (mjlab G1 palm sites) in the wrist-yaw link frames; tracked-body indices of those links
from .dimensions import HAND

# Inspire: centre of the palm (hand base link, which spans x = 0.04..0.18 of the wrist-yaw frame)
# Dex3-1 rev A: palm box spans x 0.041..0.128 of the wrist-yaw frame
PALM_OFFSET = (0.11, 0.0, 0.0) if HAND == "inspire" else (0.085, 0.0, 0.0) if HAND == "dex3" else (0.08, 0.0, 0.0)
WRIST_IDS = (10, 13)
# DEX grasp point (wrist-yaw frame, y mirrored for the left hand): where the held object's surface faces the palm. Found by
# a collision search with the Inspire MJCF for a 7 cm upright cylinder (tools/inspire_grasp_search.py): the Inspire fingers
# are short (bases at x ~ 0.18) and the thumb's proximal capsule stands ~1.7 cm proud of the palm face, so an object
# can't sit flush on the palm; a stable wrap is object axis at x ~ 0.19-0.20 with its surface 3.5-6 cm off the palm
# (y), fingers touching at ~0.5 rad and the opposed thumb (yaw >= 0.6) at pitch ~0.05.
# 2026-11-16: moved onto the palm surface the retargeted reference grasps with (multiagent-data-processing/processing_rl/
# egohand/grasp_synth.py: cylinder axis at x 0.123, y 0.065 in the wrist-yaw frame, palm face at y ~0.03). The old point
# (0.20, 0.04) sat 4.6-4.8 cm off the bottle even in the reference grasp (tools/check_contact_reward.py).
# 2026-11-17 (v10): SM_GRASP_X moves the point along the palm. Kinematic map (scratchpad oppmap.py: 5 tips on a r 3.8 cm
# cylinder, no penetration, thumb vs finger angle about the axis): with the bottle axis at x <= 0.12 (where this point pulls
# it) the thumb can't get round (<= 107 deg); at x 0.16-0.18 with a straight opposed thumb (yaw 1.0-1.3, pitch 0) it's
# 145-177 deg with all tips touching. The refined reference holds the bottle at axis x 0.15-0.19; v9c's sims at 0.08-0.12.
# Dex3-1 rev A (2026-11-18): on the palm face (y 0.017), ahead of the thumb column (x ~0.065); SM_GRASP_X moves it.
GRASP_POINT = ((float(os.environ.get("SM_GRASP_X", "0.10")), 0.017, 0.0) if HAND == "dex3" else
               (float(os.environ.get("SM_GRASP_X", "0.12")), 0.03, 0.0))
# per-hand joint layout of the actuated finger joints for the DEX terms: flexion sign (+1 / -1 closes, 0: swivel / yaw), the
# fingertip each flexion joint moves (index into kinematics.finger_tips, thumb first; -1: none) and the fingers that oppose the
# thumb in grasp_v2 (Inspire: index..ring; Dex3: index, middle)
_HCS = HAND_CLOSE_SIGN[: NUM_HJ // 2] if NUM_HJ else []
JOINT_TIP = ([-1, 0, 0, 2, 2, 1, 1] if HAND == "dex3" else [-1, 0, 1, 2, 3, 4]) if NUM_HJ else []
OPP_FINGERS = slice(1, 3) if HAND == "dex3" else slice(1, 4)
TIP_W = [1.5] + [1.0] * (NUM_TIPS - 1)  # thumb weighted 1.5 in the grasp terms


def grasp_points(Pw, Rw) -> torch.Tensor:
    """Power-grasp points (B, 2, 3) of the left / right hands from the wrist-yaw link poses."""
    off = torch.tensor([[GRASP_POINT[0], -GRASP_POINT[1], GRASP_POINT[2]], list(GRASP_POINT)], device=Pw.device, dtype=Pw.dtype)
    return Pw + (Rw * off.unsqueeze(-2)).sum(-1)

# Table A.1 sensor noise (uniform half-widths), plus the reference-relative orientation
OBS_NOISE = torch.cat(
    (
        torch.full((NQ,), 0.01),
        torch.full((NQ,), 0.5),
        torch.full((3,), 0.2),
        torch.full((3,), 0.05),
        torch.zeros(NQ),
        torch.full((6,), 0.05),
        torch.cat((torch.full((3,), 0.01), torch.full((6,), 0.02))) if HAS_BOX else torch.zeros(0),
        torch.full((GLOBAL_OBS_DIM,), 0.02),
    )
)
# normalization of the obs before the policy (qd and angular velocity are large)
OBS_SCALE = torch.cat(
    (torch.ones(NQ), torch.full((NQ,), 0.1), torch.full((3,), 0.25), torch.ones(3), torch.ones(NQ), torch.ones(6),
     torch.ones(BOX_OBS_DIM), torch.ones(GLOBAL_OBS_DIM))
)
# box terms (humanoid-mimic G1-SMTrack-Lift): box_pos weight 1.0, box_ori weight 0.5
# DEX: finger tracking (weight 0.5) and palm-object proximity on contact frames (weight 0.5)
W_HAND, W_GRASP = float(os.environ.get("SM_W_HAND", "0.5")), float(os.environ.get("SM_W_GRASP", "1.0"))
# grasp v2 (2026-11-16, after v4/v5 kept palm-only holds): see MDP.grasp_v2. Off by default (old runs reproduce).
GRASP_V2 = os.environ.get("SM_GRASP_V2", "0") == "1"
# Astra review (2026-11-18, results/astra_dex3_egohand_transfer_2026-11-18.md). All off by default (old runs reproduce).
#   SM_PAD_DIST: grasp_v2 measures fingertips at the PAD (capsule axis end minus the capsule radius, kinematics.tip_r) and
#     penalizes penetration (|d|); the axis end sat ~1.1 cm off a touched surface (Dex3) and d < 0 was clamped to a free 0.
#   SM_GRASP_ROLE: on box-type objects (table, box) grasp_v2's opposition term (thumb vs fingers about the object's z axis:
#     a bottle wrap) becomes a CONTACT-ROLE term: each tip should touch the object face its reference tip faces (the face of the
#     object box nearest the reference tip, per frame), e.g. the table clamp's thumb on the top, index / middle on the underside.
#     The z-axis opposition could not be earned on the clamp (thumb and fingers on the same side about z).
#   SM_FINGER_OVER_TOL (rad): with SM_GRASP_V2 the holding hand's flexion joints are tracked one-sided (closing past the
#     reference is free); closing more than this past the reference is penalized again. Default: unbounded.
PAD_DIST = os.environ.get("SM_PAD_DIST", "0") == "1"
GRASP_ROLE = os.environ.get("SM_GRASP_ROLE", "0") == "1"
FINGER_OVER_TOL = float(os.environ.get("SM_FINGER_OVER_TOL", "inf"))
# v2: weight of the HOLDING hand's grasp score inside r_grasp (the touch / cradle penalties keep weight 1 x W_GRASP). Run v6
# (W_GRASP 3 on everything) tripled the 'don't touch before your hold' penalty too and learned not to reach (2026-11-16).
W_HOLD = float(os.environ.get("SM_W_HOLD", "3.0"))
# v8 (2026-11-16, user: v7's grasps are loose, H's fingers jitter 5-20x C's on holds). Both off by default (old runs reproduce).
#   SM_SQUEEZE: share of the holding hand's grasp score paid for SQUEEZING: a touching finger's PD target closed past its
#     actual angle (the blocked finger then presses on the object). Proximity alone paid a resting touch the same as a grip.
#   SM_W_FRATE: action-rate penalty on the finger actions of HOLDING hands only (the global w_action_rate spreads -0.1 over
#     all 41 actions; the fingers chattered on holds with nothing pulling an over-closed finger back under one-sided tracking).
SQUEEZE = float(os.environ.get("SM_SQUEEZE", "0.0"))
# SM_OBJ_REL_HANDS (2026-11-17, run v8d): while a hand holds the object (reference hand_weight), its wrist position is tracked
# RELATIVE TO THE SIMULATED OBJECT (reference wrist - reference object + sim object) instead of the root-anchored world target,
# blended by the hold weight. The hand-object relation is the recorded one (no reference edit); the receiver follows where the
# giver actually holds the object. v8d: H's left hand tracked its world target, C held the bottle ~6 cm off its reference, and
# H's fingers ended under the bottle's base (the recorded grip is 2.5 cm from the bottom). Translation only: a cylinder's spin is
# free, and a rotated target would make the wrist chase the object's orientation error too.
OBJ_REL_HANDS = os.environ.get("SM_OBJ_REL_HANDS", "0") == "1"
# SM_W_GRIPZ (2026-12-06): reward the holding hand's grip HEIGHT along the object axis matching the reference's (std
# SM_GRIPZ_STD m). With the scanned bottle the policy drifted from the recorded side grip to a grasp over the cap.
# SM_TASK_ARM / SM_W_GOALOBJ (2026-12-07, task-goal run): with demo-only references the receiver ignored the goal: an 8 cm
# move to the goal gained ~0.47 on the 10 cm-wide object term but cost about as much through the demo elbow target and the
# arm gate. TASK_ARM shifts the holding / approaching hand's elbow target by the planned object offset; W_GOALOBJ adds a
# 3 cm-wide object term.
TASK_ARM = os.environ.get("SM_TASK_ARM", "0") == "1"
# SM_TASK_WRIST (2026-12-07, v4): v3 still set the bottle down on the demo spot whatever the goal (goal-swap probe: all four
# goals ended within 2 cm of each other); the holding wrist tracked the SIMULATED object, so carrying it anywhere was neutral.
TASK_WRIST = os.environ.get("SM_TASK_WRIST", "0") == "1"
W_GOALOBJ, GOALOBJ_STD = float(os.environ.get("SM_W_GOALOBJ", "0")), float(os.environ.get("SM_GOALOBJ_STD", "0.03"))
ELBOW_IDS = (9, 12)  # left / right elbow links in TRACKED_BODIES (ARM_IDS = elbow, wrist per side)
W_GRIPZ, GRIPZ_STD = float(os.environ.get("SM_W_GRIPZ", "0")), float(os.environ.get("SM_GRIPZ_STD", "0.03"))
WRIST_IDS = (10, 13)  # left/right wrist-yaw links in TRACKED_BODIES (hand_weight order L, R)
# feet (2026-11-17, table carry v1: H dragged its feet, ankle lifted < 2 cm all take; the ankles are 2 of 14 bodies in a 0.3 m
# position term, so lifting them earned ~nothing). SM_W_FOOT: extra tracking term exp(-e / SM_FOOT_STD^2) on the two ankles
# (anchored like the body term). SM_W_FOOT_SLIP: penalty on the robot ankle's horizontal speed (m/s) while the REFERENCE foot is
# planted (ankle below SM_FOOT_STANCE_Z and slower than 0.15 m/s): Weave's foot-sliding term. Both off by default.
W_FOOT = float(os.environ.get("SM_W_FOOT", "0.0"))
FOOT_STD = float(os.environ.get("SM_FOOT_STD", "0.05"))
W_FOOT_SLIP = float(os.environ.get("SM_W_FOOT_SLIP", "0.0"))
FOOT_STANCE_Z = float(os.environ.get("SM_FOOT_STANCE_Z", "0.045"))
ANKLE_IDS = (3, 6)  # left/right ankle-roll links in TRACKED_BODIES
W_FRATE = float(os.environ.get("SM_W_FRATE", "0.0"))  # grasp = InterMimic-style contact promote/penalize (fingertips + palm), 2026-11-16
# DEX (2026-11-16, user: borrow InterMimic's ideas, keep the sum-of-kernels structure): interaction term (every tracked
# body's vector to the nearest object-surface point vs the reference's), and a soft arm-tracking gate on the HOI terms
W_INT = 1.0
ARM_IDS = (9, 10, 12, 13)  # left/right elbow and wrist-yaw links in TRACKED_BODIES
# normalization constant (PSI's reward threshold, logged returns, G_max): deliberately WITHOUT W_HOLD, so grasp-v2 runs keep the same
# thresholds as v4/v5 (adding it raised PSI's bar from 6.0 to 8.4 per step and PSI never filled; first v7 attempt, 2026-11-16)
MAX_STEP_REWARD = (4 * 1.0 + 2 * 0.5 + W_FOOT + ((1.0 + 1.0) if DEX else 1.5 if HAS_BOX else 0.0) + ((W_HAND + W_GRASP + W_INT) if DEX else 0.0)) * CONTROL_DT


@dataclass
class RewardCfg:
    body_pos_std: float = 0.3
    body_ori_std: float = 0.4
    body_linvel_std: float = 1.0
    body_angvel_std: float = 3.14
    root_pos_std: float = float(os.environ.get("SM_ROOT_POS_STD", "0.3"))  # m; v4 (global obs) tightens it
    root_ori_std: float = 0.4
    w_action_rate: float = float(os.environ.get("SM_W_ARATE", "-0.1"))  # SM_W_ARATE (2026-12-07): stronger smoothing (jitter)
    w_joint_limit: float = -2.0
    soft_limit_factor: float = 0.9
    term_height: float = 0.25
    term_tilt: float = 0.8
    box_pos_std: float = 0.1
    box_ori_std: float = 0.4
    w_box_pos: float = 1.0
    w_box_ori: float = 0.5
    term_box: float = 0.3
    hand_q_std: float = float(os.environ.get("SM_HAND_Q_STD", "0.3"))  # rad RMS over a hand's 6 actuated joints (0.3: ~0 reward and flat gradient at the 0.4-0.7 rad finger errors of runs v2/v3)
    grasp_std: float = 0.05  # m, grasp point (palm surface at the knuckles) to the object surface on reference contact frames
    contact_std: float = 0.02  # m, fingertip / palm point to object surface for the holding hand (promote)
    touch_d: float = 0.015  # m, a point this close to the object surface counts as touching (penalize on non-holding hands)
    wrist_touch_d: float = 0.03  # m, wrist this close to the object = forearm cradle (penalized on every hand)
    term_contact: float = 0.08  # m, a fully holding hand's grasp point this far from the object surface ends the episode
    hold_grace: int = 20  # reference frames (0.4 s) a hand must have held before losing contact terminates
    int_std: float = 0.10  # m, body-to-object-surface vector error (InterMimic E_d), weighted toward bodies near the object
    arm_gate_std: float = 0.08  # m, elbow/wrist position error scale of the HOI gate
    squeeze_delta: float = 0.15  # rad, PD-target overshoot past the actual finger angle that earns the full squeeze score
    term_tilt_obj: float = 0.342  # cos(70 deg): only a toppled axis-symmetric object ends the episode (45 deg ended every episode at releases, run handover_take03_int)


def flatten_state(S) -> torch.Tensor:
    p, R, v, w, q, qd = S[:6]
    parts = [p, mat_to_quat(R), v, w, q, qd]
    if HAS_BOX:
        bp, bR, bv, bw = S[6:10]
        parts += [bp, mat_to_quat(bR), bv, bw]
    if HAS_DUO:
        p1, R1, v1, w1, q1, qd1 = S[10:16]
        parts += [p1, mat_to_quat(R1), v1, w1, q1, qd1]
    return torch.cat(parts, -1)


def unflatten_state(x: torch.Tensor):
    S = (x[..., 0:3], quat_to_mat(x[..., 3:7]), x[..., 7:10], x[..., 10:13], x[..., 13:42], x[..., 42:71])
    if HAS_BOX:
        b = ROBOT_STATE_DIM
        S = S + (x[..., b : b + 3], quat_to_mat(x[..., b + 3 : b + 7]), x[..., b + 7 : b + 10], x[..., b + 10 : b + 13])
    if HAS_DUO:
        b = ROBOT_STATE_DIM + BOX_STATE_DIM
        y = x[..., b:]
        S = S + (y[..., 0:3], quat_to_mat(y[..., 3:7]), y[..., 7:10], y[..., 10:13], y[..., 13:42], y[..., 42:71])
    return S


def palms(kin_out) -> torch.Tensor:
    """World positions of the two palm points (B, 2, 3) from the tracked-body FK output."""
    idx = list(WRIST_IDS)
    return palms_from_wrists(kin_out[0][..., idx, :], kin_out[1][..., idx, :, :])


def palms_from_wrists(Pw, Rw) -> torch.Tensor:
    """Palm points (B, 2, 3) from the wrist-yaw link poses (B,2,3), (B,2,3,3)."""
    off = torch.tensor(PALM_OFFSET, device=Pw.device, dtype=Pw.dtype)
    return Pw + (Rw * off).sum(-1)


def box_features(S, wrists) -> torch.Tensor:
    """Heading-invariant box features: pose/velocity in the robot heading frame, height, palms in the box frame."""
    p, R = S[0], S[1]
    bp, bR, bv, bw = S[6:10]
    Ht = yaw_mat(R).transpose(-1, -2)
    pl = palms_from_wrists(*wrists) - bp.unsqueeze(-2)
    pl_b = (bR.transpose(-1, -2).unsqueeze(-3) @ pl.unsqueeze(-1)).squeeze(-1)
    return torch.cat(
        (
            (Ht @ (bp - p).unsqueeze(-1)).squeeze(-1),
            mat_to_6d(Ht @ bR),
            (Ht @ bv.unsqueeze(-1)).squeeze(-1),
            (Ht @ bw.unsqueeze(-1)).squeeze(-1),
            bp[..., 2:3],
            pl_b.flatten(-2),
        ),
        -1,
    )


BOX_FEAT_DIM = 3 + 6 + 3 + 3 + 1 + 6 if HAS_BOX else 0


# SM_OBJ_HULL (2026-12-06): the cylinder object's radius varies with height like the scanned bottle (tools/bottle_hull.py
# prof_z / prof_r: radius / max radius at height z / half height). Distances use r(z), so a hand over the narrow neck no
# longer scores as on the bottle (run wm_insp_t06_bottlemesh_v1 drifted to a cap grasp between 22k and 24k).
_PROF = None
if os.environ.get("SM_OBJ_HULL") and os.environ.get("SM_OBJ_PROFILE", "1") == "1":
    import numpy as _np

    _h = _np.load(os.environ["SM_OBJ_HULL"])
    if "prof_z" in _h.files:
        _PROF = (torch.tensor(_h["prof_z"], dtype=torch.float32), torch.tensor(_h["prof_r"], dtype=torch.float32))


def _prof_radius(zn: torch.Tensor):
    """Relative radius r(z)/r_max and its slope d(r/r_max)/d(z/hh) at normalized heights zn (clamped to [-1, 1])."""
    pz, pr = (t.to(zn.device) for t in _PROF)
    z = zn.clamp(-1.0, 1.0)
    i = torch.bucketize(z.contiguous(), pz).clamp(1, len(pz) - 1)
    z0, z1, r0, r1 = pz[i - 1], pz[i], pr[i - 1], pr[i]
    t = ((z - z0) / (z1 - z0).clamp(min=1e-6)).clamp(0, 1)
    return r0 + t * (r1 - r0), (r1 - r0) / (z1 - z0).clamp(min=1e-6)


def object_surface_dist(x, bp, bR, m, f) -> torch.Tensor:
    """Signed distance (B, K) of points x (B, K, 3) to the object surface (box or z-axis cylinder of the frame's take)."""
    xl = (bR.transpose(-1, -2).unsqueeze(-3) @ (x - bp.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1)
    he = m.obj_half[f].unsqueeze(-2)  # (B, 1, 3): box half-extents, or (r, r, half height)
    qb = xl.abs() - he
    d_box = torch.linalg.vector_norm(qb.clamp(min=0), dim=-1) + qb.amax(-1).clamp(max=0)
    if _PROF is not None:  # revolved profile: radial gap to r(z), projected on the wall normal (slope correction)
        rel, slope = _prof_radius(xl[..., 2] / he[..., 2])
        cosw = torch.rsqrt(1 + (slope * he[..., 0] / he[..., 2]) ** 2)
        dr = (torch.linalg.vector_norm(xl[..., :2], dim=-1) - he[..., 0] * rel) * cosw
    else:
        dr = torch.linalg.vector_norm(xl[..., :2], dim=-1) - he[..., 0]
    dz = xl[..., 2].abs() - he[..., 2]
    qc = torch.stack((dr, dz), -1)
    d_cyl = torch.linalg.vector_norm(qc.clamp(min=0), dim=-1) + qc.amax(-1).clamp(max=0)
    return torch.where(m.obj_axis_sym[f].unsqueeze(-1), d_cyl, d_box)


def object_closest_point(x, bp, bR, he, cyl) -> torch.Tensor:
    """Closest point (B, K, 3) on the object surface (box or z-axis cylinder with half-extents he = (r, r, hh)) to points x
    (B, K, 3), in world. Points inside are projected to the nearest face (rare: bodies don't enter the object)."""
    xl = (bR.transpose(-1, -2).unsqueeze(-3) @ (x - bp.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1)
    hb = he.unsqueeze(-2)
    c_box = torch.maximum(torch.minimum(xl, hb), -hb)
    rho = torch.linalg.vector_norm(xl[..., :2], dim=-1, keepdim=True).clamp(min=1e-6)
    rad = hb[..., :1] * _prof_radius(xl[..., 2:3] / hb[..., 2:3])[0] if _PROF is not None else hb[..., :1]
    xy = xl[..., :2] * torch.clamp(rad / rho, max=1.0)
    c_cyl = torch.cat((xy, torch.maximum(torch.minimum(xl[..., 2:3], hb[..., 2:3]), -hb[..., 2:3])), -1)
    c = torch.where(cyl.view(*cyl.shape, 1, 1), c_cyl, c_box)
    return bp.unsqueeze(-2) + (bR.unsqueeze(-3) @ c.unsqueeze(-1)).squeeze(-1)


def invariant_features(S) -> torch.Tensor:
    """Heading- and position-invariant state features: height, tilt (6D), body-frame velocities, joints."""
    p, R, v, w, q, qd = S[:6]
    H = yaw_mat(R)
    Rt = R.transpose(-1, -2)
    return torch.cat(
        (
            p[..., 2:3],
            mat_to_6d(H.transpose(-1, -2) @ R),
            (Rt @ v.unsqueeze(-1)).squeeze(-1),
            (Rt @ w.unsqueeze(-1)).squeeze(-1),
            q,
            qd,
        ),
        -1,
    )


INV_DIM = 1 + 6 + 3 + 3 + NQ + NQ


class MDP:
    def __init__(self, kin: G1Kinematics, motion: MotionLib, default_q: torch.Tensor, cfg: RewardCfg = RewardCfg()):
        self.kin, self.motion, self.cfg = kin, motion, cfg
        self.default_q = default_q
        mid, half = (kin.q_lo + kin.q_hi) / 2, (kin.q_hi - kin.q_lo) / 2
        self.soft_lo, self.soft_hi = mid - half * cfg.soft_limit_factor, mid + half * cfg.soft_limit_factor
        dev = default_q.device
        self.obs_noise = OBS_NOISE.to(dev)
        self.obs_scale = OBS_SCALE.to(dev)
        self._role_n = self._reference_roles() if (DEX and HAS_BOX and GRASP_ROLE) else None

    @torch.no_grad()
    def _reference_roles(self, chunk: int = 4096) -> torch.Tensor:
        """(N_frames, 2, NUM_TIPS, 3) outward normal (object frame) of the object-box face each REFERENCE fingertip is nearest to
        (SM_GRASP_ROLE). Box SDF: the axis with the largest |x| - half-extent, signed by x."""
        m = self.motion
        out = []
        for s0 in range(0, m.num_frames, chunk):
            fv = torch.arange(s0, min(s0 + chunk, m.num_frames), device=m.q.device)
            Pw, Rw = self.kin.wrist_poses(m.root_p[fv], m.root_R[fv], m.q[fv])
            tips = self.kin.finger_tips(Pw, Rw, m.q[fv][..., 29:])  # (F, 2, NUM_TIPS, 3)
            bR = m.box_R[fv][:, None, None]
            xl = (bR.transpose(-1, -2) @ (tips - m.box_p_demo[fv][:, None, None]).unsqueeze(-1)).squeeze(-1)
            ax = (xl.abs() - m.obj_half[fv][:, None, None]).argmax(-1)
            n = torch.nn.functional.one_hot(ax, 3).float() * torch.sign(xl).gather(-1, ax.unsqueeze(-1))
            out.append(n)
        return torch.cat(out)

    # ---------------- observation ----------------
    def obs(self, S, a_prev, xi, f) -> torch.Tensor:
        """Noise-free proprioceptive observation (+ reference-relative root orientation)."""
        p, R, v, w, q, qd = S[:6]
        Rt = R.transpose(-1, -2)
        dq0 = xi[..., 1:30]
        if DEX:  # no sim joint-offset randomization on the fingers
            dq0 = torch.cat((dq0, dq0.new_zeros(*dq0.shape[:-1], NUM_HJ)), -1)
        g_b = -R[..., 2, :]  # R^T (0,0,-1)
        rel = mat_to_6d(Rt @ self.motion.root_R[f])
        parts = [q - self.default_q - dq0, qd, (Rt @ w.unsqueeze(-1)).squeeze(-1), g_b, a_prev, rel]
        if HAS_BOX:
            bp, bR = S[6], S[7]
            parts += [(Rt @ (bp - p).unsqueeze(-1)).squeeze(-1), mat_to_6d(Rt @ bR)]
        if GLOBAL_OBS:
            parts.append((Rt @ (self.motion.root_p[f] - p).unsqueeze(-1)).squeeze(-1))
            if HAS_BOX:
                parts.append((Rt @ (self.motion.box_p_demo[f] - p).unsqueeze(-1)).squeeze(-1))
        return torch.cat(parts, -1)

    def add_noise(self, o: torch.Tensor) -> torch.Tensor:
        return o + (2 * torch.rand_like(o) - 1) * self.obs_noise

    # ---------------- reward / termination ----------------
    def reward(self, S, f, a, a_prev, terms: bool = False):
        """Per-step reward (already multiplied by dt) comparing S with reference frame f."""
        c, m = self.cfg, self.motion
        p, R, v, w, q, qd = S[:6]
        bp, bR, bv, bw = self.kin.forward(p, R, v, w, q, qd)
        rp, rR = m.root_p[f], m.root_R[f]
        # reference bodies re-anchored to the robot's root (xy + yaw), as in BeyondMimic
        dR = yaw_mat(R @ rR.transpose(-1, -2))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        ref_bp = anchor.unsqueeze(-2) + ((dR.unsqueeze(-3) @ (m.body_p[f] - rp.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1))
        ref_bR = dR.unsqueeze(-3) @ m.body_R[f]
        if TASK_ARM:  # task-goal clips: the elbow targets of a hand that holds / approaches the object follow the planned
            # object path's offset from the demo (rewards only; the policy inputs stay the demo's)
            off = (dR @ (m.box_p[f] - m.box_p_demo[f]).unsqueeze(-1)).squeeze(-1)  # (B, 3)
            rw = m.rel_weight[f].clamp(0, 1)  # (B, 2) L, R
            ref_bp = ref_bp.clone()
            for h, ib in enumerate(ELBOW_IDS):
                ref_bp[..., ib, :] = ref_bp[..., ib, :] + rw[..., h : h + 1] * off
        e_body = ((ref_bp - bp) ** 2).sum(-1)  # (B, n_bodies)
        if DEX and OBJ_REL_HANDS:
            hw_ = m.rel_weight[f].clamp(0, 1)  # (B, 2) hold weight (+ approach / retreat ramps in task-goal clips)
            wi = list(WRIST_IDS)
            anchor_obj = S[6]
            if TASK_WRIST:  # task-goal clips, from the handover on: the holding wrist follows the PLANNED object path to the
                # goal (a direct tracking pull; following the simulated object made carrying it anywhere reward-neutral)
                anchor_obj = torch.where(m.goal_phase[f].unsqueeze(-1), m.box_p[f], S[6])
            ref_obj = m.body_p[f][..., wi, :] - m.box_p_demo[f].unsqueeze(-2) + anchor_obj.unsqueeze(-2)  # (B, 2, 3)
            e_obj = ((ref_obj - bp[..., wi, :]) ** 2).sum(-1)
            e_body = e_body.clone()
            e_body[..., wi] = (1 - hw_) * e_body[..., wi] + hw_ * e_obj
        e_pos = e_body.mean(-1)
        e_ori = rot_angle_sq(ref_bR, bR).mean(-1)
        e_lv = ((m.body_v[f] - bv) ** 2).sum(-1).mean(-1)
        e_av = ((m.body_w[f] - bw) ** 2).sum(-1).mean(-1)
        e_rp = ((rp - p) ** 2).sum(-1)
        e_ro = rot_angle_sq(rR, R)
        r_track = (
            torch.exp(-e_pos / c.body_pos_std**2)
            + torch.exp(-e_ori / c.body_ori_std**2)
            + torch.exp(-e_lv / c.body_linvel_std**2)
            + torch.exp(-e_av / c.body_angvel_std**2)
            + 0.5 * torch.exp(-e_rp / c.root_pos_std**2)
            + 0.5 * torch.exp(-e_ro / c.root_ori_std**2)
        )
        foot_terms = {}
        if W_FOOT > 0 or W_FOOT_SLIP > 0:
            ai = list(ANKLE_IDS)
            if W_FOOT > 0:
                e_foot = ((ref_bp[..., ai, :] - bp[..., ai, :]) ** 2).sum(-1).mean(-1)
                r_track = r_track + W_FOOT * torch.exp(-e_foot / FOOT_STD**2)
                foot_terms["e_foot"] = e_foot
            if W_FOOT_SLIP > 0:
                stance = ((m.body_p[f][..., ai, 2] < FOOT_STANCE_Z) & (m.body_v[f][..., ai, :2].norm(dim=-1) < 0.15)).float()
                slip = (stance * torch.sqrt((bv[..., ai, :2] ** 2).sum(-1) + 1e-6)).sum(-1)
                r_track = r_track - W_FOOT_SLIP * slip
                foot_terms["foot_slip"] = slip
        if HAS_BOX:
            e_bp = ((m.box_p[f] - S[6]) ** 2).sum(-1)
            e_bo = rot_angle_sq(m.box_R[f], S[7])
            if hasattr(m, "obj_axis_sym"):  # cylinder: only the axis direction counts; 2 (1 - cos) ~ angle^2, smooth at 0
                cz = (m.box_R[f][..., :, 2] * S[7][..., :, 2]).sum(-1)
                e_bo = torch.where(m.obj_axis_sym[f], 2 * (1 - cz), e_bo)
            r_obj = c.w_box_pos * torch.exp(-e_bp / c.box_pos_std**2) + c.w_box_ori * torch.exp(-e_bo / c.box_ori_std**2)
            if not DEX:
                r_track = r_track + r_obj
        hterms = {}
        if DEX:
            # object terms 1 + 1 (orientation weight raised from 0.5: run contact2 tipped the bottle over in H's hand)
            r_obj = torch.exp(-e_bp / c.box_pos_std**2) + torch.exp(-e_bo / c.box_ori_std**2)
            if W_GOALOBJ > 0:  # tight object-position term (task goals: the last few cm to the goal)
                r_obj = r_obj + W_GOALOBJ * torch.exp(-e_bp / GOALOBJ_STD**2)
            r_hand, r_grasp, hterms = self.hand_reward(S, f, a)
            # InterMimic E_d: each tracked body's vector to its nearest object-surface point vs the reference's, weighted
            # toward the bodies the reference has close to the object (world frame: the cylinder's spin doesn't matter)
            cyl = m.obj_axis_sym[f]
            he = m.obj_half[f]
            d_sim = object_closest_point(bp, S[6], S[7], he, cyl) - bp
            d_ref = object_closest_point(m.body_p[f], m.box_p_demo[f], m.box_R[f], he, cyl) - m.body_p[f]
            w = 1.0 / ((d_ref**2).sum(-1) + 0.1**2)
            w = w / w.sum(-1, keepdim=True)
            e_int = (w * ((d_sim - d_ref) ** 2).sum(-1)).sum(-1)
            r_int = torch.exp(-e_int / c.int_std**2)
            # soft gate (not InterMimic's full product: a product of steep kernels starves the analytic policy gradient
            # far from the reference): the HOI terms pay at most half when the elbows/wrists are off the human motion
            e_arm = e_body[..., list(ARM_IDS)].mean(-1)
            gate = 0.5 + 0.5 * torch.exp(-e_arm / c.arm_gate_std**2)
            r_track = r_track + gate * (r_obj + W_HAND * r_hand + W_GRASP * r_grasp) + W_INT * r_int
            hterms = {**hterms, "e_int": e_int, "e_arm": e_arm, "gate": gate}
            if W_GRIPZ > 0:  # holding hands: palm grasp point's height along the object axis = the reference grip's
                Pw, Rw = self.kin.wrist_poses(p, R, q)
                Pr, Rr_ = self.kin.wrist_poses(m.root_p[f], m.root_R[f], m.q[f])
                z_sim = ((grasp_points(Pw, Rw) - S[6].unsqueeze(-2)) * S[7][..., :, 2].unsqueeze(-2)).sum(-1)  # (B, 2)
                z_ref = ((grasp_points(Pr, Rr_) - m.box_p_demo[f].unsqueeze(-2)) * m.box_R[f][..., :, 2].unsqueeze(-2)).sum(-1)
                hw_ = m.hand_weight[f].clamp(0, 1)
                e_gz = (hw_ * (z_sim - z_ref) ** 2).sum(-1) / hw_.sum(-1).clamp(min=1e-6)
                r_track = r_track + W_GRIPZ * (hw_.amax(-1) > 0.05).float() * torch.exp(-e_gz / GRIPZ_STD**2)
                hterms["e_grip_z"] = e_gz
        r_rate = ((a - a_prev) ** 2).sum(-1)
        if DEX and W_FRATE > 0:  # holding hands' finger actions only
            hw_ = m.hand_weight[f].clamp(0, 1)
            fr = ((a - a_prev)[..., 29:] ** 2).unflatten(-1, (2, NUM_HJ // 2)).sum(-1)  # (B, 2)
            r_rate = r_rate + (W_FRATE / -c.w_action_rate) * (hw_ * fr).sum(-1)
        r_lim = (torch.relu(q - self.soft_hi) + torch.relu(self.soft_lo - q)).sum(-1)
        r = (r_track + c.w_action_rate * r_rate + c.w_joint_limit * r_lim) * CONTROL_DT
        if terms:
            extra = {"e_box_pos": e_bp, "e_box_ori": e_bo} if HAS_BOX else {}
            return r, {**extra, **hterms, **foot_terms,
                "track": r_track * CONTROL_DT,
                "e_body_pos": e_pos,
                "e_body_ori": e_ori,
                "e_root_pos": e_rp,
                "action_rate": r_rate,
                "joint_limit": r_lim,
            }
        return r

    def hand_reward(self, S, f, a=None):
        """DEX terms in [0, 1] (B,).
        Finger tracking: each hand weighted by its reference confidence (a hand with confidence c earns (1 - c) for free).
        Contact (InterMimic-style promote / penalize, per hand, from the reference's contact weights hand_weight):
          holding hand: the 5 fingertips and the palm grasp point should be on the object surface (a flat palm with straight
          fingers leaves the tips off a cylinder, so this asks for a wrap);
          non-holding hand: none of those points may touch the object (no second-hand clamp, no early grab);
          every hand: the wrist must stay off the object (no forearm cradle)."""
        c, m = self.cfg, self.motion
        q, bxp, bxR = S[4], S[6], S[7]
        conf = m.hand_conf[f]
        e, r_hand2 = self.finger_track(q[..., 29:], m.q[f][..., 29:], conf, m.hand_weight[f].clamp(0, 1))
        r_hand = r_hand2.mean(-1)
        Pw, Rw = self.kin.wrist_poses(S[0], S[1], q)
        tips = self.kin.finger_tips(Pw, Rw, q[..., 29:])  # (B, 2, NUM_TIPS, 3)
        pts = torch.cat((tips, grasp_points(Pw, Rw).unsqueeze(-2)), -2)  # (B, 2, NUM_TIPS + 1, 3)
        d = object_surface_dist(pts.flatten(-3, -2), bxp, bxR, m, f).unflatten(-1, (2, NUM_TIPS + 1))  # (B, 2, NUM_TIPS + 1)
        d_w = object_surface_dist(Pw, bxp, bxR, m, f)  # (B, 2)
        hw = m.hand_weight[f].clamp(0, 1)
        # release grace: a hand that held within the last ~0.3 s is not penalized for still touching (the penalty rewarded
        # snapping the hand off the object at a release, which tipped it; Fable review)
        recent = torch.stack([m.hand_weight[(f - k).clamp(min=0)] for k in (5, 10, 15)], 0).amax(0).clamp(0, 1)
        pen_w = (1 - hw) * (1 - recent)
        pw = d.new_tensor([0.5] + [1.0] * NUM_TIPS)  # thumb at half weight (its reference closure is the least consistent)
        promote = (torch.exp(-(d.clamp(min=0) ** 2) / c.contact_std**2) * pw).sum(-1) / pw.sum()
        if GRASP_V2:
            dg = d
            if PAD_DIST:  # tips at the pad surface; the palm grasp point is already on the palm face
                dg = torch.cat((d[..., :NUM_TIPS] - self.kin.tip_r, d[..., NUM_TIPS:]), -1)
            promote = self.grasp_v2(tips, grasp_points(Pw, Rw), dg, bxp, bxR, f=f)
        sq_score = None
        if SQUEEZE > 0 and a is not None:
            sq_score = self.squeeze(q[..., 29:], a[..., 29:], d)
            promote = (1 - SQUEEZE) * promote + SQUEEZE * sq_score
        touch = torch.sigmoid((c.touch_d - d) / 0.005).mean(-1)
        cradle = torch.sigmoid((c.wrist_touch_d - d_w) / 0.005)
        w_hold = W_HOLD if GRASP_V2 else 1.0
        r_grasp = ((hw * w_hold * promote + pen_w * (1 - touch) + (1 - hw - pen_w)) * (1 - 0.5 * cradle)).mean(-1)
        extra = {} if sq_score is None else {"squeeze": (hw * sq_score).sum(-1) / hw.sum(-1).clamp(min=1e-6)}
        return r_hand, r_grasp, {**extra, "e_hand_q": e.mean(-1), "palm_obj_dist": (hw * d[..., NUM_TIPS]).sum(-1) / hw.sum(-1).clamp(min=1e-6),
                                 "tip_obj_dist": (hw * d[..., :NUM_TIPS].mean(-1)).sum(-1) / hw.sum(-1).clamp(min=1e-6)}

    def finger_track(self, qh, qh_ref, conf, hw):
        """Finger tracking per hand: error (B, 2) and kernel reward (B, 2) weighted by the reference confidence.
        SM_GRASP_V2: on holding hands (weight hw) the flexion joints (thumb pitch, 4 fingers) are one-sided: only being MORE OPEN
        than the reference is penalized. The (human) reference closure is often too open to touch the bottle at the policy's
        wrist, so two-sided tracking pulled the fingers away from the contact the grasp term asks for (diagnosis 2026-11-16)."""
        diff = (qh - qh_ref).unflatten(-1, (2, NUM_HJ // 2))  # (B, 2, per-hand joints)
        if GRASP_V2:
            sign = diff.new_tensor(HAND_CLOSE_SIGN).view(2, NUM_HJ // 2)  # more open = -sign * diff > 0
            one = torch.where(sign != 0, (-diff * sign).clamp(min=0) + (diff * sign - FINGER_OVER_TOL).clamp(min=0), diff)
            sq = hw.unsqueeze(-1) * one**2 + (1 - hw.unsqueeze(-1)) * diff**2
        else:
            sq = diff**2
        e = sq.mean(-1)
        return e, conf * torch.exp(-e / self.cfg.hand_q_std**2) + (1 - conf)

    def squeeze(self, qh, ah, d):
        """Per-hand squeeze score in [0, 1] (B, 2) (SM_SQUEEZE, v8). For the flexion joints [thumb pitch, index, middle, ring,
        pinky], the PD target (the env's clamp(default + HAND_ACTION_SCALE * a, lo, hi)) closed past the actual angle by up to
        squeeze_delta, gated by that digit's tip touching the object (d < touch_d, soft): a blocked finger pressing on the
        object, not a finger still moving (an untouching finger earns nothing for a closed target). Thumb weighted 1.5."""
        c = self.cfg
        if not hasattr(self, "_h_def"):
            dv = qh.device
            self._h_def = torch.tensor(hand_act_default_list(), device=dv)
            self._h_lo, self._h_hi = torch.tensor(HAND_ACT_LO, device=dv), torch.tensor(HAND_ACT_HI, device=dv)
        tgt = torch.minimum(torch.maximum(self._h_def + HAND_ACTION_SCALE * ah, self._h_lo), self._h_hi)
        # q detached: the overshoot must be bought with the COMMAND. Through q, d(push)/dq = -1 rewarded a finger lagging OPEN
        # behind its target (signed finger gradients went negative under SM_SQUEEZE 0.3: run v8, 4k diagnosis, 2026-11-16)
        sign = tgt.new_tensor(HAND_CLOSE_SIGN).view(2, NUM_HJ // 2)
        over = ((tgt - qh.detach()).unflatten(-1, (2, NUM_HJ // 2)) * sign)  # (B, 2, per-hand joints), + = commanded more closed
        jt = [j for j, t in enumerate(JOINT_TIP) if t >= 0]  # flexion joints and the tip each one moves
        tip = torch.tensor([JOINT_TIP[j] for j in jt], device=d.device)
        push = over[..., jt].clamp(min=0, max=c.squeeze_delta) / c.squeeze_delta
        touch = torch.sigmoid((c.touch_d - d[..., tip]) / 0.005)
        w = d.new_tensor([TIP_W[int(t)] for t in tip])
        return (push * touch * w).sum(-1) / w.sum()

    def grasp_v2(self, tips, gp, d, bxp, bxR, lam: float = 0.10, w_tail: float = 0.5, f=None):
        """Holding-hand grasp score in [0, 1] (B, 2), replacing the contact promote term when SM_GRASP_V2=1.
        Diagnosis (FEATS Feat 3, tests 1/3, runs v4/v5): with promote = mean of exp(-d^2 / 2 cm^2) over 5 tips + palm, a palm-only
        hold scored 0.18 of a full wrap's 1.0 (worth ~3-5% of the step reward) and tips > 4 cm away got no gradient.
          k(d)  = (1 - w_tail) exp(-d^2 / contact_std^2) + w_tail (1 - min(d, lam) / lam)   (k(0) = 1; the linear tail keeps a
                  constant pull out to lam = 10 cm; an exponential tail's pull still faded: kernel sweep 2026-11-16)
          fing  = weighted mean of k over the 5 tips (thumb 1.5, others 1)
          palm  = k(palm grasp point)
          opp   = (1 - cos angle between the thumb tip's and the index-to-ring tips' radial directions about the bottle axis) / 2,
                  gated by sqrt(k(thumb) * k(mean of those fingers)): thumb and fingers on opposite sides (force closure)
          score = 0.6 * fing * (0.5 + 0.5 palm) + 0.4 * opp      (the palm only counts together with the fingers)"""
        c = self.cfg
        dp = d.abs() if PAD_DIST else d.clamp(min=0)
        k = (1 - w_tail) * torch.exp(-(dp**2) / c.contact_std**2) + w_tail * (1 - dp.clamp(max=lam) / lam)  # (B, 2, NUM_TIPS + 1)
        wf = d.new_tensor(TIP_W)
        fing = (k[..., :NUM_TIPS] * wf).sum(-1) / wf.sum()
        palm = k[..., NUM_TIPS]
        # radial directions in the object frame (z = axis)
        xl = (bxR.transpose(-1, -2).unsqueeze(-3).unsqueeze(-3) @ (tips - bxp.unsqueeze(-2).unsqueeze(-2)).unsqueeze(-1)).squeeze(-1)  # (B,2,5,3)
        rad = xl[..., :2] / torch.linalg.vector_norm(xl[..., :2], dim=-1, keepdim=True).clamp(min=1e-4)
        u_t = rad[..., 0, :]
        u_f = rad[..., OPP_FINGERS, :].mean(-2)
        u_f = u_f / torch.linalg.vector_norm(u_f, dim=-1, keepdim=True).clamp(min=1e-4)
        opp = 0.5 * (1 - (u_t * u_f).sum(-1))
        opp = opp * (k[..., 0] * k[..., OPP_FINGERS].mean(-1)).clamp(min=1e-6).sqrt()
        if self._role_n is not None and f is not None:
            # contact roles (SM_GRASP_ROLE): tip centre past its reference face's plane (on that side of the object: within 5 mm of
            # it or beyond, soft), times its surface kernel; thumb weighted as in fing. Bottles keep the opposition term.
            n = self._role_n[f]  # (B, 2, NUM_TIPS, 3)
            he = self.motion.obj_half[f].unsqueeze(-2).unsqueeze(-2)
            s = (xl * n).sum(-1) - (he * n.abs()).sum(-1)
            on = torch.sigmoid((s + 0.005) / 0.003)
            role = (on * k[..., :NUM_TIPS] * wf).sum(-1) / wf.sum()
            opp = torch.where(self.motion.obj_axis_sym[f].unsqueeze(-1), opp, role)
        return 0.6 * fing * (0.5 + 0.5 * palm) + 0.4 * opp

    def obj_tilt_cos(self, S, f) -> torch.Tensor:
        """(B,) cos of the angle between the simulated and reference object z axes for axis-symmetric objects (1 otherwise)."""
        m = self.motion
        cz = (m.box_R[f][..., :, 2] * S[7][..., :, 2]).sum(-1)
        return torch.where(m.obj_axis_sym[f], cz, torch.ones_like(cz))

    def contact_lost(self, S, f) -> torch.Tensor:
        """(B,) distance excess of the fully holding hands' grasp points beyond term_contact (<= 0: in contact). -inf if none hold."""
        m = self.motion
        Pw, Rw = self.kin.wrist_poses(S[0], S[1], S[4])
        d = object_surface_dist(grasp_points(Pw, Rw), S[6], S[7], m, f)  # (B, 2)
        # only ESTABLISHED holds: the hand has held for >= hold_grace reference frames (InterMimic ends an episode only after
        # contact has been lost for 10+ frames; an instant check killed every episode at the handover, before the receiver
        # could close, run handover_take03_contact). Reference frames, so a clip's first hold_grace frames never count
        # (the hand_weight lookback is clamped at frame 0 and could only see the previous clip if a clip starts mid-hold).
        g = self.cfg.hold_grace
        full = (m.hand_weight[f] > 0.95) & (m.hand_weight[(f - g).clamp(min=0)] > 0.95)
        return torch.where(full, d - self.cfg.term_contact, torch.full_like(d, -1.0)).amax(-1)

    def termination(self, S, f) -> torch.Tensor:
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        term = (e_z > self.cfg.term_height) | (e_tilt > self.cfg.term_tilt)
        if HAS_BOX:
            term = term | (torch.linalg.vector_norm(self.motion.box_p[f] - S[6], dim=-1) > self.cfg.term_box)
        if DEX:  # InterMimic-style interaction early termination: a hand that should hold the object has let go
            term = term | (self.contact_lost(S, f) > 0) | (self.obj_tilt_cos(S, f) < self.cfg.term_tilt_obj)
        return term

    def termination_reasons(self, S, f) -> dict:
        """Each termination check separately (B,) bools, plus the values they threshold; for evaluation logs."""
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        out = {"fall_height": (e_z > self.cfg.term_height, e_z), "fall_tilt": (e_tilt > self.cfg.term_tilt, e_tilt)}
        if HAS_BOX:
            e_b = torch.linalg.vector_norm(self.motion.box_p[f] - S[6], dim=-1)
            out["object_drift"] = (e_b > self.cfg.term_box, e_b)
        if DEX:
            cl = self.contact_lost(S, f)
            out["contact_lost"] = (cl > 0, cl + self.cfg.term_contact)
            tc = self.obj_tilt_cos(S, f)
            out["object_tilt"] = (tc < self.cfg.term_tilt_obj, torch.rad2deg(torch.acos(tc.clamp(-1, 1))))
        return out

    def soft_termination(self, S, f, tz: float = 0.02, tt: float = 0.04) -> torch.Tensor:
        """Differentiable termination probability for imagined rollouts."""
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        alive = (1 - torch.sigmoid((e_z - self.cfg.term_height) / tz)) * (1 - torch.sigmoid((e_tilt - self.cfg.term_tilt) / tt))
        if HAS_BOX:
            e_b = torch.linalg.vector_norm(self.motion.box_p[f] - S[6], dim=-1)
            alive = alive * (1 - torch.sigmoid((e_b - self.cfg.term_box) / tz))
        if DEX:
            # own temperature: with tz = 0.02 and an 8 cm margin, a PERFECT hold (d = 0) had sigmoid(-4) = 1.8% termination per
            # imagined step (survival <= 0.56 over 32 steps in every hold, although the sim never terminates there; Fable review)
            alive = alive * (1 - torch.sigmoid(self.contact_lost(S, f) / 0.008))
            alive = alive * (1 - torch.sigmoid((self.cfg.term_tilt_obj - self.obj_tilt_cos(S, f)) / tt))
        return 1 - alive

    def critic_features(self, S, f, xi) -> torch.Tensor:
        """Critic input: invariant state, goal, sim context, and robot-vs-reference errors."""
        m = self.motion
        p, R, v, w, q, qd = S[:6]
        H = yaw_mat(R)
        Ht = H.transpose(-1, -2)
        rp, rR = m.root_p[f], m.root_R[f]
        bp = self.kin.forward(p, R, v, w, q, qd, vel=False)[0]
        dR = yaw_mat(R @ rR.transpose(-1, -2))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        ref_bp = anchor.unsqueeze(-2) + ((dR.unsqueeze(-3) @ (m.body_p[f] - rp.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1))
        e_body = (Ht.unsqueeze(-3) @ (ref_bp - bp).unsqueeze(-1)).squeeze(-1).flatten(-2)
        e_root = (Ht @ (rp - p).unsqueeze(-1)).squeeze(-1)
        rel = mat_to_6d(R.transpose(-1, -2) @ rR)
        parts = [invariant_features(S), m.q[f] - q, e_body, e_root, rel, xi]
        if HAS_BOX:
            bxp, bxR, bxv, bxw = S[6:10]
            Rt = R.transpose(-1, -2)
            parts += [
                (Rt @ (bxp - p).unsqueeze(-1)).squeeze(-1),
                mat_to_6d(Rt @ bxR),
                (Rt @ bxv.unsqueeze(-1)).squeeze(-1),
                (Rt @ bxw.unsqueeze(-1)).squeeze(-1),
                (Ht @ (m.box_p[f] - bxp).unsqueeze(-1)).squeeze(-1),
            ]
        return torch.cat(parts, -1)


CRITIC_EXTRA = NQ + 14 * 3 + 3 + 6 + XI_DIM + (18 if HAS_BOX else 0)


def normalize_xi(xi: torch.Tensor) -> torch.Tensor:
    return torch.cat(((xi[..., :1] - 0.75) / 0.45, xi[..., 1:30] / 0.01, xi[..., 30:33] / 0.05), -1)
