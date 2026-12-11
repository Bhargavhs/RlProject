"""N G1s sharing one box (SM_AGENTS=N_max): motion library, observations, rewards, critic, world model.

State ``S = (p, R, v, w, q, qd, bp, bR, bv, bw)``. The six robot tensors carry an agent axis just
before their feature axes, ``(..., N, ·)``; the four box tensors are ``(..., ·)``. Takes with fewer
agents than ``N_max`` are padded: the extra slots hold a placeholder reference and a robot parked away
from the scene, and an agent mask ``(..., N)`` (from the take, i.e. from the frame index) removes them
from every reward, termination, pooling and loss.

All agents share one policy and run as one batch (per-agent rows ``M = B * N``, agent index fastest),
so the agent count only sets the batch size. Everything here is N-agnostic in its weights:

* **policy**: the own observation of mdp.py, plus each partner's pose and velocity in the own pelvis
  frame. A shared encoder embeds each partner, then masked mean/max pooling (DeepSets-style) gives a
  fixed-size, order-free summary for any number of partners.
* **world model**: factored and shared. A message network embeds every agent relative to the box;
  the masked mean/max pool of the messages is the scene context. A per-agent head predicts each
  robot's increment from its own features + context, and a box head predicts the box increment from
  the box features + context. BPTT through it still couples the agents (the gradient of one agent's
  return reaches every other agent's actions through the context and the box).
* **critic**: per-agent values of the joint return from own features, own goal, pooled features of
  all agents and pooled partner poses; the joint value is their masked mean.

Objects: the library may mix tasks (folders of takes, each with its own agent count and its own object).
``MultiMotion`` keeps an object table (distinct ``(type, half_extents, mass)``) and an object id per take;
the state always carries one object (the env's active one). With ``obj_desc`` on, a fixed per-take object
descriptor (half-extents / 0.2, mass / 1.5) is appended to the policy's own observation, the critic's
per-agent input and the world model's agent / message / box inputs. Off (the default), nothing changes.
"""

from __future__ import annotations

import glob
import os

import torch
import torch.nn as nn

from .dimensions import DEX, HAS_MULTI, NQ, NUM_AGENTS, ROBOT_STATE_DIM, XI_DIM
from .dimensions import HAND, NUM_HJ, NUM_TIPS
from .robot import HAND_ACT_HI, HAND_ACT_LO, HAND_ACTION_SCALE, HAND_CLOSE_SIGN, HAND_THUMB_PITCH_IDX, hand_act_default_list
from .kinematics import G1Kinematics
from .mdp import BOX_FEAT_DIM, CRITIC_EXTRA, INV_DIM, JOINT_TIP, MDP, NUM_J, OBS_DIM, box_features, invariant_features, normalize_xi
from .motion import CONTROL_DT as CONTROL_DT_M
from .motion import MotionLib, load_npz_clip
from .multi_tasks import take_agents, task_name, task_takes
from .networks import RunningNorm, mlp, run_mlp
from .rotations import mat_to_6d, mat_to_quat, quat_to_mat, so3_exp, so3_log, yaw_mat

assert HAS_MULTI, "supermimic.multi needs SM_AGENTS=<N_max>"

PARTNER_FEAT = 12  # partner pelvis position, rot6d, linear velocity in the own pelvis frame
SLOT = PARTNER_FEAT + 1  # + valid flag
PARTNER_NOISE = torch.cat((torch.full((3,), 0.02), torch.full((6,), 0.02), torch.full((3,), 0.1)))
_RT = (1, 2, 1, 1, 1, 1)  # trailing feature dims of the robot tensors
_BT = (1, 2, 1, 1)  # ... and of the box tensors
# object descriptor (obj_desc): box half-extents (3) / OBJ_HALF_SCALE, mass (1) / OBJ_MASS_SCALE. Other object
# types later extend this (e.g. a type one-hot); OBJ_DESC_DIM is the only size the networks see.
# With SM_DEX the descriptor also carries a shape one-hot (box, cylinder): 6 dims.
OBJ_DESC_DIM = 6 if DEX else 4
OBJ_HALF_SCALE, OBJ_MASS_SCALE = 0.2, 1.5
OBJ_TYPES = ("box", "cylinder")


def obs_dim(n_max: int = NUM_AGENTS, obj_desc: bool = False) -> int:
    return OBS_DIM + (OBJ_DESC_DIM if obj_desc else 0) + (n_max - 1) * SLOT


def object_descriptor(obj: dict) -> list[float]:
    """half_extents is the bounding box (cylinder: r, r, half height)."""
    assert DEX or obj["type"] in ("box", "table"), f"{obj}: non-box objects need SM_DEX (type one-hot in the descriptor)"
    d = [h / OBJ_HALF_SCALE for h in obj["half_extents"]] + [obj["mass"] / OBJ_MASS_SCALE]
    # a table's object frame / extents are its tabletop's (box SDF): one-hot 'box'
    typ = "box" if obj["type"] == "table" else obj["type"]
    return d + [float(typ == t) for t in OBJ_TYPES] if DEX else d


class MultiMotion:
    """Per-slot references: slot k's clips (one per take) at frames ``f + k * off`` of one MotionLib.

    ``ref_dir/a{k}/<take>.npz`` for k < n_agents(take) (tools/retarget_carry.py layout). Padded slots
    reuse agent 0's clip as a placeholder; they are masked everywhere.

    ``tasks``: list of (dir, takes or None) instead of one ``ref_dir``: the takes of all tasks in one library,
    named ``task/take`` (task = the dir's basename), each with its own agent count and object. Without it,
    take names are plain (the single-task form). Object table: ``objects`` (distinct ``(type, half_extents, mass)``
    in take order), ``take_obj`` (C,) object id per take, ``obj_id(f)`` / ``desc(f)`` from slot-0 frames.
    """

    def __init__(self, ref_dir: str | None, kin: G1Kinematics, device: str, takes: list[str] | None = None, n_max: int = NUM_AGENTS,
                 tasks: list[tuple[str, list[str] | None]] | None = None):
        if tasks is None:
            f0 = sorted(glob.glob(os.path.join(ref_dir, "a0", "*.npz")))
            names = [os.path.splitext(os.path.basename(f))[0] for f in f0]
            if takes:
                names = [n for n in names if n in takes]
            assert names, f"no clips in {ref_dir}/a0"
            entries = [(ref_dir, nm) for nm in names]
        else:
            entries = [(d, nm) for d, t in tasks for nm in task_takes(d, t)]
            names = [f"{task_name(d)}/{nm}" for d, nm in entries]
            assert names, f"no clips in tasks {tasks}"
            assert len(set(names)) == len(names), f"duplicate task/take names {names}"
        n_agents = [take_agents(d, nm) for d, nm in entries]
        assert max(n_agents) <= n_max, f"take with {max(n_agents)} agents > SM_AGENTS={n_max}"
        C = len(names)
        clips = []
        for k in range(n_max):
            for (d, nm), full, n in zip(entries, names, n_agents):
                c = load_npz_clip(os.path.join(d, f"a{k if k < n else 0}", nm + ".npz"))
                c["name"] = f"a{k}/{full}"
                clips.append(c)
        for i in range(C):
            assert all(clips[k * C + i]["p"].shape[0] == clips[i]["p"].shape[0] for k in range(n_max)), f"{names[i]}: agent clip lengths differ"
        self.m = MotionLib(None, kin, device, clips=clips, multi_object=tasks is not None)
        self.n_max, self.n_clips, self.names = n_max, C, names
        self.off = int(self.m.clip_start[C]) if n_max > 1 else self.m.num_frames
        self.n_agents = torch.tensor(n_agents, device=device)
        self.nb0 = int((self.m.bin_clip < C).sum())  # bins of slot 0 (= one per take second)
        self._slots = torch.arange(n_max, device=device)
        # object table: one object per take (all its agents' clips carry the same box)
        self.objects, take_obj = [], []
        for i in range(C):
            c = clips[i]
            obj = {"type": c.get("object_shape", "box"), "half_extents": tuple(round(float(h), 6) for h in c["box_half_extents"]),
                   "mass": round(float(c["box_mass"]), 6)}  # fmt: skip
            if "object_parts" in c:  # table: the simulator body's boxes (tabletop frame)
                obj["parts"] = c["object_parts"]
            for k in range(1, n_agents[i]):
                ck = clips[k * C + i]
                assert tuple(round(float(h), 6) for h in ck["box_half_extents"]) == obj["half_extents"], f"{names[i]}: agents' boxes differ"
            if obj not in self.objects:
                self.objects.append(obj)
            take_obj.append(self.objects.index(obj))
        self.n_obj = len(self.objects)
        # static colliders (e.g. a table as box primitives) per take, padded to the most any take has: (C, K, 10) =
        # [pos xyz, quat wxyz, half-extents xyz] in the reference world; take_n_static (C,) valid counts
        st = [clips[i].get("static_boxes", torch.zeros(0, 10)) for i in range(C)]
        self.n_static = max([int(x.shape[0]) for x in st] + [0])
        self.take_static = torch.zeros(C, self.n_static, 10, device=device)
        for i, x in enumerate(st):
            self.take_static[i, : x.shape[0]] = x.to(device)
        self.take_n_static = torch.tensor([int(x.shape[0]) for x in st], device=device)
        # static box half-extents must agree across takes per slot (one asset per slot)
        self.static_half = self.take_static[0, :, 7:10].clone() if C else torch.zeros(0, 3, device=device)
        for i in range(C):
            k = int(self.take_n_static[i])
            assert torch.allclose(self.take_static[i, :k, 7:10], self.static_half[:k], atol=1e-4), f"{names[i]}: static box sizes differ from take 0"
        self.take_obj = torch.tensor(take_obj, dtype=torch.long, device=device)
        self.obj_desc = torch.tensor([object_descriptor(o) for o in self.objects], dtype=torch.float32, device=device)  # (K, OBJ_DESC_DIM)

    def fv(self, f: torch.Tensor) -> torch.Tensor:
        """Per-agent reference frames (..., N) from slot-0 frames (...)."""
        return f.unsqueeze(-1) + self._slots * self.off

    def mask(self, f: torch.Tensor) -> torch.Tensor:
        """Active agents (..., N) of the take that slot-0 frame f belongs to."""
        return self._slots < self.n_agents[self.m.clip_id[f]].unsqueeze(-1)

    def obj_id(self, f: torch.Tensor) -> torch.Tensor:
        """Object id (...) of the take that slot-0 frame f belongs to."""
        return self.take_obj[self.m.clip_id[f]]

    def desc(self, f: torch.Tensor) -> torch.Tensor:
        """Object descriptor (..., OBJ_DESC_DIM) of the take that slot-0 frame f belongs to."""
        return self.obj_desc[self.obj_id(f)]


# ------------------------------------------------------------------------------------------------ state layout
def flatten_state(S) -> torch.Tensor:
    p, R, v, w, q, qd, bp, bR, bv, bw = S
    rob = torch.cat((p, mat_to_quat(R), v, w, q, qd), -1)  # (..., N, 71)
    return torch.cat((rob.flatten(-2), bp, mat_to_quat(bR), bv, bw), -1)


def unflatten_state(x: torch.Tensor, n: int = NUM_AGENTS):
    r = x[..., : ROBOT_STATE_DIM * n].unflatten(-1, (n, ROBOT_STATE_DIM))
    b = x[..., ROBOT_STATE_DIM * n :]
    return (r[..., 0:3], quat_to_mat(r[..., 3:7]), r[..., 7:10], r[..., 10:13], r[..., 13 : 13 + NQ], r[..., 13 + NQ : 13 + 2 * NQ],
            b[..., 0:3], quat_to_mat(b[..., 3:7]), b[..., 7:10], b[..., 10:13])  # fmt: skip


def views(S):
    """Per-agent single-robot states (M, ·) with the box repeated per agent: every mdp.py head applies."""
    N = S[0].shape[-2]
    rob = tuple(x.reshape(-1, *x.shape[x.dim() - t :]) for x, t in zip(S[:6], _RT))
    box = tuple(x.unsqueeze(x.dim() - t).expand(*x.shape[: x.dim() - t], N, *x.shape[x.dim() - t :]).reshape(-1, *x.shape[x.dim() - t :])
                for x, t in zip(S[6:10], _BT))  # fmt: skip
    return rob + box


FINGER_RESID = os.environ.get("SM_FINGER_RESID", "0") == "1"  # see MultiMDP.finger_bias
# SM_BODY_RESID (2026-12-06): the body actions become a residual on the NEXT reference frame (PD target = ref q + alpha * a)
# instead of an offset from the default pose. Diagnosis: Inspire runs swung the arm 45-80 deg off the reference in the
# first 0.2 s after every reset (policy outputs; replaying the reference tracks within 3 deg), knocking the bottle over.
BODY_RESID = os.environ.get("SM_BODY_RESID", "0") == "1"
ACT_BIAS = FINGER_RESID or BODY_RESID  # actions get mdp.finger_bias(f) added (env / world model see absolute actions)
FINGER_MARGIN = float(os.environ.get("SM_FINGER_MARGIN", "0.15"))
# penalty on the size of the finger RESIDUAL (policy finger output, before the reference bias), per step: the policy decoder is
# linear and unbounded, so without it v9 drove single fingers 1 rad past or below the reference (C left index 1.36 vs 0.36,
# middle 0.14 vs 0.37 at 4k) and the reference closure stopped being the default (2026-11-17)
W_FRES = float(os.environ.get("SM_W_FRES", "0.0"))
# v9c (2026-11-17): grasp primitive through the same bias. SM_FINGER_MARGIN >= 1.5 makes holding hands' flexion targets fully
# closed (clamped at the joint limits): blocked fingers squeeze at the 3 Nm effort limit (force-limited closing, like the
# Inspire's grasp mode). SM_FINGER_YAW: thumb yaw target on holds at least this (opposition; the human reference thumbs are
# barely opposed: H left yaw -0.1, C right pitch 0.03), blended by the hold weight.
FINGER_YAW = float(os.environ.get("SM_FINGER_YAW", "-1"))
# thumb sweep at v9c's 4k holds: bending the thumb (pitch) moved C left's tip AWAY from the bottle, while C right needed pitch
# ~0.3; no single closure fits. SM_FINGER_CLOSE_THUMB=0 leaves the thumb pitch out of the closing margin (yaw opposition only),
# and SM_W_FRES_THUMB scales the residual penalty on the two thumb joints so the policy can set them
FINGER_CLOSE_THUMB = os.environ.get("SM_FINGER_CLOSE_THUMB", "1") == "1"
W_FRES_THUMB = float(os.environ.get("SM_W_FRES_THUMB", "1.0"))
# v10 (2026-11-17): thumb pitch target on holds (blended by the hold weight; < 0 = off). The kinematic map: a bent thumb
# (pitch 0.3-0.6, what v9c's closing margin commands) can't oppose a r 3.8 cm bottle at any placement (<= 94 deg); a straight
# one (pitch 0) with yaw 1.0-1.3 opposes at 145-177 deg once the bottle sits at x 0.16-0.18 (see mdp.GRASP_POINT)
FINGER_THUMB_PITCH = float(os.environ.get("SM_FINGER_THUMB_PITCH", "-1"))  # rad past the reference closure on holding hands' flexion joints


def agents(x: torch.Tensor, d: int) -> torch.Tensor:
    """(..., N*d) joint -> (M, d) per agent."""
    return x.reshape(-1, d)


def joint(x: torch.Tensor, n: int = NUM_AGENTS) -> torch.Tensor:
    """(M, d) per agent -> (M/N, N*d) joint."""
    return x.reshape(-1, n * x.shape[-1])


def normalize_xi_multi(xi: torch.Tensor) -> torch.Tensor:
    return normalize_xi(xi.unflatten(-1, (-1, XI_DIM))).flatten(-2)


def masked_pool(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Mean | max over the set axis -2 of x (..., K, D) restricted to m (..., K); zeros for empty sets."""
    D = x.shape[-1]
    if x.shape[-2] == 0:
        return x.new_zeros(*x.shape[:-2], 2 * D)
    mf = m.unsqueeze(-1)
    n = mf.sum(-2).clamp(min=1)
    mean = torch.where(mf, x, 0.0).sum(-2) / n
    mx = torch.where(mf, x, -1e9).amax(-2)
    return torch.cat((mean, torch.where(mf.any(-2), mx, 0.0)), -1)


_PIDX: dict = {}


def partner_index(n: int, device) -> torch.Tensor:
    """(N, N-1): the other slots of each agent."""
    key = (n, str(device))
    if key not in _PIDX:
        _PIDX[key] = torch.tensor([[j for j in range(n) if j != i] for i in range(n)], dtype=torch.long, device=device).reshape(n, n - 1)
    return _PIDX[key]


def partner_feats(S, mask):
    """Partner poses in each agent's pelvis frame (..., N, N-1, 12) and their validity (..., N, N-1)."""
    p, R, v = S[0], S[1], S[2]
    idx = partner_index(p.shape[-2], p.device)
    Rt = R.transpose(-1, -2).unsqueeze(-3)
    po, Ro, vo = p[..., idx, :], R[..., idx, :, :], v[..., idx, :]
    f = torch.cat(((Rt @ (po - p.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1), mat_to_6d(Rt @ Ro), (Rt @ vo.unsqueeze(-1)).squeeze(-1)), -1)
    valid = mask[..., idx]
    return torch.where(valid.unsqueeze(-1), f, 0.0), valid


class MultiMDP:
    def __init__(self, mdp: MDP, mm: MultiMotion, obj_desc: bool = False):
        self.mdp, self.mm = mdp, mm
        self.partner_noise = PARTNER_NOISE.to(mdp.default_q.device)
        self.od = OBJ_DESC_DIM if obj_desc else 0
        self.own_dim = OBS_DIM + self.od  # own observation (+ object descriptor) before the partner slots
        self.own_noise = torch.cat((self.mdp.obs_noise, self.mdp.obs_noise.new_zeros(self.od)))

    def _desc_rows(self, f, n_rows):
        """Object descriptor per agent row (M, OBJ_DESC_DIM) from slot-0 frames f (...)."""
        d = self.mm.desc(f)
        return d.unsqueeze(-2).expand(*d.shape[:-1], self.mm.n_max, self.od).reshape(n_rows, self.od)

    def finger_bias(self, f):
        """SM_FINGER_RESID (v9, 2026-11-17; Fable review): joint action offset (B, N*NUM_J) that makes the reference finger
        closure the policy's ZERO action: finger PD target = ref hand_q (+ SM_FINGER_MARGIN on the flexion joints of
        holding hands, a default squeeze) + HAND_ACTION_SCALE * policy output. Body actions get 0. The policy's finger
        outputs become a residual; the env / world model still see absolute actions, so nothing else changes.
        Diagnosis it addresses: the far fingers were COMMANDED open, and in imagination the open hold was a stationary point
        of the objective, so the wrap had to be discovered through a ~1% shaping term."""
        md = self.mdp
        fv = self.mm.fv(f)  # (B, N)
        qh = md.motion.q[fv][..., NUM_J - NUM_HJ:]  # (B, N, NUM_HJ) reference finger targets
        hw = md.motion.hand_weight[fv].clamp(0, 1).repeat_interleave(NUM_HJ // 2, -1)  # (B, N, NUM_HJ)
        # margins are closing MAGNITUDES, applied along each joint's closing direction (Dex3: left / right signs differ;
        # Inspire: all +1, so unchanged); non-flexion joints (Inspire thumb yaw, Dex3 thumb_0) take their margin as is
        sign = qh.new_tensor(HAND_CLOSE_SIGN)
        flex = sign.abs()
        sdir = torch.where(sign != 0, sign, torch.ones_like(sign))
        thumb_flex = qh.new_tensor([float(t == 0) for t in JOINT_TIP]).repeat(2)  # the thumb's flexion joints
        close = flex if FINGER_CLOSE_THUMB else flex * (1 - thumb_flex)
        margin = FINGER_MARGIN * close
        hc = getattr(md.motion, "hold_close", None)
        if hc is not None:  # grasp-specific closing default from the reference (e.g. table clamp: flat fingers press up, thumb down)
            hcf = hc[fv]
            margin = torch.where(torch.isnan(hcf), margin.expand_as(hcf), hcf)
        tgt = qh + sdir * margin * hw
        if FINGER_YAW >= 0:
            yaw = 1 - flex
            tgt = tgt + yaw * hw * (FINGER_YAW - tgt).clamp(min=0)
        if FINGER_THUMB_PITCH >= 0:
            pit = qh.new_tensor([float(j == HAND_THUMB_PITCH_IDX) for j in range(NUM_HJ // 2)]).repeat(2)
            tgt = tgt + pit * hw * (sdir * FINGER_THUMB_PITCH - tgt)
        if not hasattr(self, "_h_def"):
            self._h_def = qh.new_tensor(hand_act_default_list())
            self._h_lo, self._h_hi = qh.new_tensor(HAND_ACT_LO), qh.new_tensor(HAND_ACT_HI)
        tgt = torch.minimum(torch.maximum(tgt, self._h_lo), self._h_hi)
        out = qh.new_zeros(*fv.shape, NUM_J)
        if FINGER_RESID:
            out[..., NUM_J - NUM_HJ:] = (tgt - self._h_def) / HAND_ACTION_SCALE
        if BODY_RESID:
            if not hasattr(self, "_alpha"):
                from .robot import G1_JOINT_NAMES, action_scale
                self._alpha = qh.new_tensor([action_scale(n) for n in G1_JOINT_NAMES])
            m = md.motion
            f1 = torch.minimum(f + 1, m.clip_end[m.clip_id[f]] - 1)  # next reference frame (the PD target is reached one step on)
            qb = m.q[self.mm.fv(f1)][..., :29]
            out[..., :29] = (qb - md.default_q[:29]) / self._alpha
        return out.flatten(-2)

    def obs(self, S, a_prev, xi, f):
        """Per-agent noise-free observations (M, obs_dim), rows (..., agent): own obs [| object descriptor] | (N-1) x [partner feats, valid]."""
        o = self.mdp.obs(views(S), agents(a_prev, NUM_J), agents(xi, XI_DIM), self.mm.fv(f).flatten())
        pf, valid = partner_feats(S, self.mm.mask(f))
        slots = torch.cat((pf, valid.unsqueeze(-1).float()), -1).flatten(-2)  # (..., N, (N-1)*13)
        if self.od:
            o = torch.cat((o, self._desc_rows(f, o.shape[0])), -1)
        return torch.cat((o, slots.reshape(o.shape[0], -1)), -1)

    def obs_hist(self, S, a_prev, xi, f):
        """Observation histories from (B, hist, ·) states: (B*N, hist, obs_dim), agent rows like ``obs``."""
        B, Hh = f.shape
        o = self.obs(S, a_prev, xi, f).view(B, Hh, self.mm.n_max, -1)
        return o.transpose(1, 2).reshape(B * self.mm.n_max, Hh, -1)

    def add_noise(self, o):
        """Uniform sensor noise; none on the valid flags and the object descriptor."""
        P = (o.shape[-1] - self.own_dim) // SLOT
        n = torch.cat((self.own_noise, torch.cat((self.partner_noise, self.partner_noise.new_zeros(1))).repeat(P)))
        return o + (2 * torch.rand_like(o) - 1) * n

    def goal(self, f, K):
        return self.mm.m.goal(self.mm.fv(f).flatten(), K)

    def _avg(self, x, mask):
        x = x.view(mask.shape)
        return torch.where(mask, x, 0.0).sum(-1) / mask.sum(-1).clamp(min=1)

    def reward(self, S, f, a, a_prev, terms: bool = False):
        """Mean of the active agents' rewards (B,)."""
        mask = self.mm.mask(f)
        out = self.mdp.reward(views(S), self.mm.fv(f).flatten(), agents(a, NUM_J), agents(a_prev, NUM_J), terms=terms)
        if FINGER_RESID and W_FRES > 0:
            res = (a - self.finger_bias(f)).unflatten(-1, (-1, NUM_J))[..., NUM_J - NUM_HJ:]  # (B, N, NUM_HJ) policy finger outputs
            wj = res.new_tensor([W_FRES_THUMB if t <= 0 else 1.0 for t in JOINT_TIP]).repeat(2)  # thumb joints: yaw/swivel (-1) + flexion (0)
            pen = (W_FRES * CONTROL_DT_M) * (wj * res**2).mean(-1).flatten()  # per agent row, like mdp.reward's
            out = (out[0] - pen, {**out[1], "finger_resid": (res**2).mean(-1).flatten()}) if terms else out - pen
        if terms:
            r, t = out
            return self._avg(r, mask), {k: self._avg(v, mask) for k, v in t.items()}
        return self._avg(out, mask)

    def termination(self, S, f):
        mask = self.mm.mask(f)
        return (self.mdp.termination(views(S), self.mm.fv(f).flatten()).view(mask.shape) & mask).any(-1)

    def termination_reasons(self, S, f) -> dict:
        """{check: (fired (B, N) bool, value (B, N))} for active agent slots."""
        mask = self.mm.mask(f)
        return {k: (v.view(mask.shape) & mask, x.view(mask.shape)) for k, (v, x) in self.mdp.termination_reasons(views(S), self.mm.fv(f).flatten()).items()}

    @torch.no_grad()
    def grasp_metrics(self, S, f) -> dict:
        """Grasp check-in on a batch of sim states (2026-11-16; train curves misled on this task). DEX only. Over active agents:
          on full-hold hands (reference hand_weight > 0.95): mean thumb / other-tip / palm distance to the object surface (cm),
            'wrap' = fraction with >= 3 tips (thumb included) within 1.5 cm, 'palm_only' = palm within 1.5 cm and <= 1 tip;
            object tilt vs the reference (deg);
          on grasp-onset hands (0.05 < hand_weight < 0.95): palm-to-object distance minus the reference's (cm; > 0 = holding
            back, the v6 failure)."""
        from .mdp import grasp_points, object_surface_dist
        mdp, m = self.mdp, self.mdp.motion
        V = views(S)
        fv = self.mm.fv(f).flatten()
        act = self.mm.mask(f).flatten()
        kin = mdp.kin
        Pw, Rw = kin.wrist_poses(V[0], V[1], V[4])
        tips = kin.finger_tips(Pw, Rw, V[4][..., 29:])
        pts = torch.cat((tips, grasp_points(Pw, Rw).unsqueeze(-2)), -2)
        d = object_surface_dist(pts.flatten(-3, -2), V[6], V[7], m, fv).unflatten(-1, (2, NUM_TIPS + 1))  # (M, 2, NUM_TIPS + 1)
        Pr, Rr = kin.wrist_poses(m.root_p[fv], m.root_R[fv], m.q[fv])
        dref = object_surface_dist(grasp_points(Pr, Rr), m.box_p[fv], m.box_R[fv], m, fv)  # (M, 2)
        hw = m.hand_weight[fv]
        hold = (hw > 0.95) & act.unsqueeze(-1)
        onset = (hw > 0.05) & (hw < 0.95) & act.unsqueeze(-1)
        out = {"n_hold": float(hold.sum()), "n_onset": float(onset.sum())}
        if hold.any():
            dh = d[hold] * 100  # (K, NUM_TIPS + 1)
            near = dh < 1.5
            n_wrap = 2 if HAND == "dex3" else 3  # tips (thumb included) within 1.5 cm for a 'wrap'
            out.update(thumb_cm=float(dh[:, 0].mean()), tips_cm=float(dh[:, 1:NUM_TIPS].mean()), palm_cm=float(dh[:, NUM_TIPS].mean()),
                       # Dex3: the thumb and at least one finger (any 2 tips let two fingers count without the thumb; Astra review)
                       wrap=float(((near[:, :NUM_TIPS].sum(-1) >= n_wrap) & (near[:, 0] if HAND == "dex3" else True)).float().mean()),
                       palm_only=float((near[:, NUM_TIPS] & (near[:, :NUM_TIPS].sum(-1) <= 1)).float().mean()))
            cz = mdp.obj_tilt_cos(V, fv)
            ah = hold.any(-1)
            out["tilt_deg"] = float(torch.rad2deg(torch.acos(cz[ah].clamp(-1, 1))).mean())
        if onset.any():
            out["onset_palm_excess_cm"] = float(((d[..., NUM_TIPS] - dref) * 100)[onset].mean())
        return out

    def soft_termination(self, S, f):
        mask = self.mm.mask(f)
        d = self.mdp.soft_termination(views(S), self.mm.fv(f).flatten()).view(mask.shape)
        return 1 - torch.where(mask, 1 - d, 1.0).prod(-1)

    def critic_input(self, S, f, xi_n, g):
        """Per-agent critic input (B, N, D): own features | own goal | pooled features of all agents | pooled partners [| object descriptor]."""
        mask = self.mm.mask(f)
        c = self.mdp.critic_features(views(S), self.mm.fv(f).flatten(), agents(xi_n, XI_DIM)).view(*mask.shape, -1)
        pooled = masked_pool(c, mask).unsqueeze(-2).expand(*c.shape[:-1], 2 * c.shape[-1])
        pf, valid = partner_feats(S, mask)
        parts = [c, g.view(*mask.shape, -1), pooled, masked_pool(pf, valid), valid.float().sum(-1, keepdim=True)]
        if self.od:
            d = self.mm.desc(f)
            parts.append(d.unsqueeze(-2).expand(*mask.shape, self.od))
        return torch.cat(parts, -1)


def pad_goal_state(sd: dict, pi, K: int, d1: int) -> dict:
    """Policy state dict whose goal frames had d0 < d1 dims (SM_GOAL_FINAL added inputs): each frame's new inputs get zero
    weights (normalizer mean 0 / var 1), so the loaded policy acts exactly as before."""
    if sd["goal_norm.mean"].shape[0] == pi.goal_norm.mean.shape[0]:
        return sd
    sd = dict(sd)
    d0 = sd["goal_norm.mean"].shape[0] // K
    assert d0 * K == sd["goal_norm.mean"].shape[0] and d1 > d0 and d1 * K == pi.goal_norm.mean.shape[0], (sd["goal_norm.mean"].shape, K, d1)
    cols = torch.cat([torch.arange(k * d1, k * d1 + d0) for k in range(K)])
    w = sd["enc.0.weight"]; w1 = w.new_zeros(w.shape[0], d1 * K); w1[:, cols] = w; sd["enc.0.weight"] = w1  # noqa: E702
    mu = sd["goal_norm.mean"].new_zeros(d1 * K); mu[cols] = sd["goal_norm.mean"]; sd["goal_norm.mean"] = mu  # noqa: E702
    va = sd["goal_norm.var"].new_ones(d1 * K); va[cols] = sd["goal_norm.var"]; sd["goal_norm.var"] = va  # noqa: E702
    print(f"[load] goal frame {d0} -> {d1} dims: new policy inputs zero-initialized", flush=True)
    return sd


def critic_in_dim(goal_dim: int, obj_desc: bool = False) -> int:
    return 3 * (INV_DIM + CRITIC_EXTRA) + goal_dim + 2 * PARTNER_FEAT + 1 + (OBJ_DESC_DIM if obj_desc else 0)


# ------------------------------------------------------------------------------------------------ networks
class MultiPolicy(nn.Module):
    """Policy of networks.py with a pooled partner encoder: a = dec(enc(g), [o_own, pool(phi(partners)), n]_{t-9:t})."""

    def __init__(self, goal_dim: int, hist: int = 10, z_dim: int = 32, partner_dim: int = 64, obj_desc: bool = False):
        super().__init__()
        self.hist, self.partner_dim = hist, partner_dim
        self.own = own = OBS_DIM + (OBJ_DESC_DIM if obj_desc else 0)  # own observation [+ object descriptor]
        self.enc = mlp(goal_dim, [2048, 1024, 512, 256], z_dim)
        self.partner = mlp(PARTNER_FEAT, [128], partner_dim)
        self.dec = mlp(z_dim + (own + 2 * partner_dim + 1) * hist, [2048, 1024, 512, 256], NUM_J)
        with torch.no_grad():
            self.dec[-1].weight.mul_(0.01)
            self.dec[-1].bias.zero_()
        self.obs_norm = RunningNorm(own)
        self.partner_norm = RunningNorm(PARTNER_FEAT)
        self.goal_norm = RunningNorm(goal_dim)

    @torch.no_grad()
    def update_norms(self, o: torch.Tensor, g: torch.Tensor, rows: torch.Tensor):
        """o (M, obs_dim), g (M, goal) noisy observations / goals; rows (M,) bool: active agents."""
        o, g = o[rows], g[rows]
        self.obs_norm.update(o[:, : self.own])
        self.goal_norm.update(g)
        sl = o[:, self.own :].unflatten(-1, (-1, SLOT))
        m = sl[..., -1] > 0.5
        if sl.shape[1] and bool(m.any()):
            self.partner_norm.update(sl[..., :-1][m])

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        """obs_hist: (M, hist, obs_dim) noisy observations, newest last."""
        z = torch.tanh(run_mlp(self.enc, self.goal_norm(goal)))
        own = self.obs_norm(obs_hist[..., : self.own])
        sl = obs_hist[..., self.own :].unflatten(-1, (-1, SLOT))
        m = sl[..., -1] > 0.5
        if sl.shape[-2]:
            pooled = masked_pool(run_mlp(self.partner, self.partner_norm(sl[..., :-1])), m)
        else:
            pooled = own.new_zeros(*own.shape[:-1], 2 * self.partner_dim)
        o = torch.cat((own, pooled, m.float().sum(-1, keepdim=True)), -1).flatten(-2)
        return run_mlp(self.dec, torch.cat((z, o), -1))


class MultiCritic(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = mlp(in_dim, [256, 128], 1)
        self.norm = RunningNorm(in_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x (..., N, D), mask (..., N) -> joint value (...): masked mean of the per-agent values."""
        v = run_mlp(self.net, self.norm(x)).squeeze(-1)
        return torch.where(mask, v, 0.0).sum(-1) / mask.sum(-1).clamp(min=1)


# ------------------------------------------------------------------------------------------------ world model
ROBOT_OUT = 3 + 3 + 3 + 3 + NUM_J + NUM_J
BOX_OUT = 12
AGENT_IN = INV_DIM + BOX_FEAT_DIM + NUM_J + XI_DIM
MSG_IN = 3 + 6 + 3 + 6 + NUM_J + NUM_J + NUM_J + 3 + XI_DIM  # pelvis pose / velocity and palms in the box frame, q, qd, a, ang. velocity in the box frame, xi
BOX_IN = 1 + 6 + 3 + 3  # height, tilt w.r.t. the box yaw frame, lin / ang velocity in the box yaw frame


def _robot_inc(Sr, Sr1):
    p, R, v, w, q, qd = Sr
    p1, R1, v1, w1, q1, qd1 = Sr1
    Ht = yaw_mat(R).transpose(-1, -2)
    Rt = R.transpose(-1, -2)
    return torch.cat(((Ht @ (p1 - p).unsqueeze(-1)).squeeze(-1), so3_log(Rt @ R1), (Rt @ (v1 - v).unsqueeze(-1)).squeeze(-1),
                      (Rt @ (w1 - w).unsqueeze(-1)).squeeze(-1), q1 - q, qd1 - qd), -1)  # fmt: skip


def _robot_apply(Sr, d):
    p, R, v, w, q, qd = Sr
    dp, dth, dv, dw, dq, dqd = d.split((3, 3, 3, 3, NUM_J, NUM_J), -1)
    H = yaw_mat(R)
    return (p + (H @ dp.unsqueeze(-1)).squeeze(-1), R @ so3_exp(dth), v + (R @ dv.unsqueeze(-1)).squeeze(-1),
            w + (R @ dw.unsqueeze(-1)).squeeze(-1), q + dq, qd + dqd)  # fmt: skip


def _box_inc(Sb, Sb1):
    bp, bR, bv, bw = Sb
    bp1, bR1, bv1, bw1 = Sb1
    Ht = yaw_mat(bR).transpose(-1, -2)
    bRt = bR.transpose(-1, -2)
    return torch.cat(((Ht @ (bp1 - bp).unsqueeze(-1)).squeeze(-1), so3_log(bRt @ bR1), (Ht @ (bv1 - bv).unsqueeze(-1)).squeeze(-1),
                      (bRt @ (bw1 - bw).unsqueeze(-1)).squeeze(-1)), -1)  # fmt: skip


def _rows(S):
    """Robot tensors (..., N, ·) -> (M, ·), with a function mapping (M, ·) back."""
    lead = S[0].shape[:-1]  # (..., N)
    return tuple(x.reshape(-1, *x.shape[x.dim() - t :]) for x, t in zip(S[:6], _RT)), lambda y: y.reshape(*lead, *y.shape[1:])


class MultiWorldModel(nn.Module):
    """Factored, shared dynamics: per-agent head and box head conditioned on pooled agent messages."""

    def __init__(self, kin: G1Kinematics, hidden=(2048, 2048, 2048), msg_dim: int = 256, box_hidden=(1024, 1024), obj_desc: bool = False):
        super().__init__()
        self.kin = kin
        self.od = od = OBJ_DESC_DIM if obj_desc else 0  # object descriptor appended to every input
        ctx = 2 * msg_dim + 1
        self.msg = nn.Sequential(mlp(MSG_IN + od, [512], msg_dim, act=nn.SiLU, layer_norm=True), nn.LayerNorm(msg_dim))
        self.agent = mlp(AGENT_IN + od + ctx, list(hidden), ROBOT_OUT, act=nn.SiLU, layer_norm=True)
        self.box = mlp(BOX_IN + od + ctx, list(box_hidden), BOX_OUT, act=nn.SiLU, layer_norm=True)
        for head in (self.agent, self.box):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        self.agent_norm, self.msg_norm, self.box_norm = RunningNorm(AGENT_IN + od), RunningNorm(MSG_IN + od), RunningNorm(BOX_IN + od)
        self.out_norm = RunningNorm(ROBOT_OUT, eps=1e-4)
        self.box_out_norm = RunningNorm(BOX_OUT, eps=1e-4)

    def raw_inputs(self, S, a, xi_n, desc=None):
        """Unnormalized per-agent inputs (..., N, AGENT_IN), messages (..., N, MSG_IN), box inputs (..., BOX_IN);
        with obj_desc, each + the object descriptor desc (..., OBJ_DESC_DIM) (required then, ignored otherwise)."""
        p, R, v, w, q, qd, bp, bR, bv, bw = S
        lead = p.shape[:-1]
        V = views(S)
        wr = self.kin.wrist_poses(V[0], V[1], V[4])
        bf = box_features(V, wr)
        agent = torch.cat((invariant_features(V), bf, agents(a, NUM_J), agents(xi_n, XI_DIM)), -1).reshape(*lead, AGENT_IN)
        bRt = bR.transpose(-1, -2).unsqueeze(-3)
        msg = torch.cat(((bRt @ (p - bp.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1), mat_to_6d(bRt @ R),
                         (bRt @ (v - bv.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1), bf[:, -6:].reshape(*lead, 6), q, qd,
                         a.unflatten(-1, (-1, NUM_J)), (bRt @ w.unsqueeze(-1)).squeeze(-1), xi_n.unflatten(-1, (-1, XI_DIM))), -1)  # fmt: skip
        Ht = yaw_mat(bR).transpose(-1, -2)
        box = torch.cat((bp[..., 2:3], mat_to_6d(Ht @ bR), (Ht @ bv.unsqueeze(-1)).squeeze(-1), (Ht @ bw.unsqueeze(-1)).squeeze(-1)), -1)
        if self.od:
            assert desc is not None, "obj_desc world model needs the object descriptor"
            dn = desc.unsqueeze(-2).expand(*lead, self.od)
            agent, msg, box = torch.cat((agent, dn), -1), torch.cat((msg, dn), -1), torch.cat((box, desc), -1)
        return agent, msg, box

    def step(self, S, a, xi_n, mask, desc=None):
        """One step for (B, ·) states, joint actions (B, N*29), xi (B, N*33), agent mask (B, N), object descriptor
        (B, OBJ_DESC_DIM) (obj_desc only). Padded agents are held."""
        agent, msg, box = self.raw_inputs(S, a, xi_n, desc)
        N = mask.shape[-1]
        e = run_mlp(self.msg, self.msg_norm(msg))
        ctx = torch.cat((masked_pool(e, mask), mask.float().sum(-1, keepdim=True)), -1)
        ya = run_mlp(self.agent, torch.cat((self.agent_norm(agent), ctx.unsqueeze(-2).expand(*ctx.shape[:-1], N, ctx.shape[-1])), -1))
        yb = run_mlp(self.box, torch.cat((self.box_norm(box), ctx), -1))
        d = ya * self.out_norm.std() + self.out_norm.mean
        db = yb * self.box_out_norm.std() + self.box_out_norm.mean
        rows, back = _rows(S)
        new = tuple(back(x) for x in _robot_apply(rows, d.reshape(-1, ROBOT_OUT)))
        m = mask
        rob = tuple(torch.where(m.reshape(*m.shape, *([1] * t)), x1, x0) for x1, x0, t in zip(new, S[:6], _RT))
        bp, bR, bv, bw = S[6:10]
        H = yaw_mat(bR)
        bdp, bdth, bdv, bdw = db.split((3, 3, 3, 3), -1)
        box1 = (bp + (H @ bdp.unsqueeze(-1)).squeeze(-1), bR @ so3_exp(bdth), bv + (H @ bdv.unsqueeze(-1)).squeeze(-1),
                bw + (bR @ bdw.unsqueeze(-1)).squeeze(-1))  # fmt: skip
        return rob + box1

    @staticmethod
    def targets(S, S1):
        """Frame-local increments S -> S1: robots (..., N, ROBOT_OUT), box (..., BOX_OUT)."""
        r0, back = _rows(S)
        r1, _ = _rows(S1)
        return back(_robot_inc(r0, r1)), _box_inc(S[6:10], S1[6:10])

    @staticmethod
    def state_error(S_hat, S):
        """Frame-local errors of S_hat w.r.t. S (layout of ``targets``)."""
        return MultiWorldModel.targets(S, S_hat)


def err_floor(device):
    robot = [torch.full((3,), 3e-3), torch.full((3,), 5e-3), torch.full((3,), 2e-2), torch.full((3,), 5e-2), torch.full((NQ,), 3e-3), torch.full((NQ,), 5e-2)]
    box = [torch.full((3,), 3e-3), torch.full((3,), 5e-3), torch.full((3,), 2e-2), torch.full((3,), 5e-2)]
    return torch.cat(robot).to(device), torch.cat(box).to(device)
