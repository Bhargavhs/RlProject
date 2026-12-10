"""Two-G1 bottle handover environment for the residual stage.

Scene per env: robot (person C), robot2 (person H), both with the primitive Inspire hands (hands.py), a free bottle
and a mocap table under the bottle's resting spots. Commands: "motion" (C, leader), "motion2" (H, follows the
leader's frame index) and "bottle" (bottle target = reference path + a start/end offset blended over the carry).

Actions (env level, 82): joint_pos (C, 29 body joints, tracker order), joint_pos2 (H, 29), hand (C, 12), hand2 (H, 12).
The residual wrapper (residual.py) fills them: frozen tracker + residual on arms/waist, grip schedule + residual on
fingers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

import mujoco
import numpy as np
import torch
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.tracking import mdp as tmdp
from mjlab.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, quat_inv, quat_mul
import mjlab.envs.mdp as mdp

from handover_rl.handsel import HAND_ACT, get_robot_cfg
from mjlab.asset_zoo.robots import G1_ACTION_SCALE
from supermimic.representations import assemble_anchor_window, motion_anchor_window, motion_goal_window
from supermimic.tasks.env_cfgs import gencoord_env_cfg

ROBOTS = ("robot", "robot2")
MOTIONS = ("motion", "motion2")
B_RADIUS, B_HALF, B_MASS = 0.036, 0.125, 0.4
TRACKER_ACTUATORS: list[str] = [   # the stock G1 action term's order (joint tree order) = the tracker's action order
  'left_hip_pitch_joint', 'left_hip_roll_joint', 'left_hip_yaw_joint', 'left_knee_joint', 'left_ankle_pitch_joint',
  'left_ankle_roll_joint', 'right_hip_pitch_joint', 'right_hip_roll_joint', 'right_hip_yaw_joint', 'right_knee_joint',
  'right_ankle_pitch_joint', 'right_ankle_roll_joint', 'waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint',
  'left_shoulder_pitch_joint', 'left_shoulder_roll_joint', 'left_shoulder_yaw_joint', 'left_elbow_joint',
  'left_wrist_roll_joint', 'left_wrist_pitch_joint', 'left_wrist_yaw_joint', 'right_shoulder_pitch_joint',
  'right_shoulder_roll_joint', 'right_shoulder_yaw_joint', 'right_elbow_joint', 'right_wrist_roll_joint',
  'right_wrist_pitch_joint', 'right_wrist_yaw_joint']
RESID_JOINTS = [j for j in TRACKER_ACTUATORS if 'shoulder' in j or 'elbow' in j or 'wrist' in j or 'waist' in j]


# --------------------------------------------------------------------------- scene entities

def _bottle_spec() -> mujoco.MjSpec:
  s = mujoco.MjSpec(); b = s.worldbody.add_body(name="bottle"); b.add_freejoint(name="bottle_joint")
  b.add_geom(name="bottle_collision", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[B_RADIUS, B_HALF, 0], mass=B_MASS,
             condim=4, friction=[1.0, 0.02, 0.001], priority=1, rgba=[0.15, 0.3, 0.1, 1], contype=9, conaffinity=13)   # bodies 1, hands 4, table 8
  return s


TABLE_HALF = (0.846 * 0.82, 0.375 * 0.82)   # the scanned rolling table's top at robot scale (k = 0.815-0.83)


def _table_spec() -> mujoco.MjSpec:
  """The tabletop as a solid slab, top at its body origin; posed per take (prep.py place_table) at reset.
  contype 8 / conaffinity 12: touches the bottle and the hands (bit 4), not the robots' bodies (bit 1): the frozen
  tracker can't step around a table, and the placement keeps the reference legs clear of it."""
  s = mujoco.MjSpec(); b = s.worldbody.add_body(name="table", mocap=True)
  b.add_geom(name="table_collision", type=mujoco.mjtGeom.mjGEOM_BOX, size=[*TABLE_HALF, 0.02], pos=[0, 0, -0.02],
             condim=3, friction=[0.8, 0.02, 0.001], rgba=[0.72, 0.55, 0.36, 1], contype=8, conaffinity=12)
  return s


# --------------------------------------------------------------------------- commands

@dataclass(kw_only=True)
class FollowerMotionCommandCfg(MotionCommandCfg):
  leader: str = "motion"

  def build(self, env):
    return FollowerMotionCommand(self, env)


class FollowerMotionCommand(MotionCommand):
  """A MotionCommand whose reset frame is the leader's (same clip order and lengths: frame indices line up)."""

  def _resample_command(self, env_ids):
    mode = self.cfg.sampling_mode
    self.cfg.sampling_mode = "uniform"
    try:
      super()._resample_command(env_ids)
    finally:
      self.cfg.sampling_mode = mode

  def _uniform_sampling(self, env_ids):
    self.time_steps[env_ids] = self._env.command_manager.get_term(self.cfg.leader).time_steps[env_ids]


@dataclass(kw_only=True)
class BottleCommandCfg(CommandTermCfg):
  bottle_files: list[str] = field(default_factory=list)
  leader: str = "motion"
  start_offset: float = 0.15      # max |xy| offset of the bottle's start spot, metres (uniform per axis)
  end_offset: float = 0.15        # max |xy| offset of the goal spot
  fixed_offsets: tuple | None = None   # (sx, sy, ex, ey) for evaluation
  resampling_time_range: tuple[float, float] = (1e9, 1e9)

  def build(self, env):
    return BottleCommand(self, env)


class BottleCommand(CommandTerm):
  cfg: BottleCommandCfg

  def __init__(self, cfg: BottleCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    d = [np.load(f) for f in cfg.bottle_files]
    cat = lambda k: torch.tensor(np.concatenate([x[k] for x in d]), device=self.device)
    self.pos, self.quat = cat("pos").float(), cat("quat").float()
    self.grip, self.holder = cat("grip").float(), cat("holder").long()
    T = [len(x["pos"]) for x in d]
    self.ends = torch.tensor(np.cumsum(T), device=self.device)
    # carry phase per frame: 0 until the first pickup, 1 after the last put-down / final frame, linear between
    ph = []
    for x in d:
      h = x["holder"]; held = np.nonzero(h >= 0)[0]
      a, b = (held[0], held[-1] + 1) if len(held) else (0, len(h))
      ph.append(np.clip((np.arange(len(h)) - a) / max(b - a, 1), 0, 1))
    self.phase = torch.tensor(np.concatenate(ph), device=self.device).float()
    self.table_top = torch.tensor([float(x["table_top"]) for x in d], device=self.device)
    self.table_xy = torch.tensor(np.stack([x["table_xy"] for x in d]), device=self.device).float()
    self.table_c = torch.tensor(np.stack([x["table_c"] for x in d]), device=self.device).float()
    self.table_yaw = torch.tensor([float(x["table_yaw"]) for x in d], device=self.device)
    self.bottle = env.scene["bottle"]; self.table = env.scene["table"]
    # start spot = first frame, goal spot = last frame (xy, world without env origin)
    self.spot = torch.stack([torch.stack([self.pos[e0, :2], self.pos[e1 - 1, :2]]) for e0, e1 in
                             zip(torch.cat([self.ends.new_zeros(1), self.ends[:-1]]).tolist(), self.ends.tolist())])
    n = self.num_envs
    self.off_s = torch.zeros(n, 2, device=self.device); self.off_e = torch.zeros(n, 2, device=self.device)
    self.frame = torch.zeros(n, dtype=torch.long, device=self.device)
    self.clip = torch.zeros(n, dtype=torch.long, device=self.device)
    self.metrics["bottle_err"] = torch.zeros(n, device=self.device)

  # -- reference
  def _target(self, frames):
    off = self.off_s + (self.off_e - self.off_s) * self.phase[frames, None]
    p = self.pos[frames].clone(); p[:, :2] += off
    return p

  @property
  def command(self):   # target bottle pos (world, without env origin) + carry phase
    return torch.cat([self._target(self.frame), self.phase[self.frame, None]], -1)

  @property
  def target_pos_w(self):
    return self._target(self.frame) + self._env.scene.env_origins

  @property
  def grip_now(self):          # (E, 2 robots, 2 hands)
    return self.grip[self.frame]

  def grip_at(self, k):
    lim = self.ends[self.clip] - 1
    return self.grip[torch.minimum(self.frame + k, lim)]

  @property
  def table_top_w(self):
    return self.table_top[self.clip] + self._env.scene.env_origins[:, 2]

  # -- command term hooks
  def _resample_command(self, env_ids):
    lead = self._env.command_manager.get_term(self.cfg.leader)
    f = lead.time_steps[env_ids]
    self.frame[env_ids] = f
    self.clip[env_ids] = torch.searchsorted(self.ends, f, right=True).clamp(max=len(self.ends) - 1)
    k = len(env_ids)
    if self.cfg.fixed_offsets is not None:
      o = torch.tensor(self.cfg.fixed_offsets, device=self.device).float()
      self.off_s[env_ids] = o[:2]; self.off_e[env_ids] = o[2:]
    else:
      self.off_s[env_ids] = (torch.rand(k, 2, device=self.device) * 2 - 1) * self.cfg.start_offset
      self.off_e[env_ids] = (torch.rand(k, 2, device=self.device) * 2 - 1) * self.cfg.end_offset
    org = self._env.scene.env_origins[env_ids]
    p = self._target(self.frame)[env_ids] + org
    q = self.quat[self.frame[env_ids]]
    # a bottle that rests on the table stands upright exactly on the top
    rest = self.holder[self.frame[env_ids]] < 0
    p[rest, 2] = self.table_top[self.clip[env_ids]][rest] + org[rest, 2] + B_HALF + 0.002
    q[rest] = torch.tensor([1.0, 0, 0, 0], device=self.device)
    vel = torch.zeros(k, 6, device=self.device)
    self.bottle.write_root_state_to_sim(torch.cat([p, q, vel], -1), env_ids=env_ids)
    c = self.clip[env_ids]; yaw = self.table_yaw[c]
    tp = torch.zeros(k, 7, device=self.device)
    tp[:, :2] = self.table_c[c] + org[:, :2]; tp[:, 2] = self.table_top[c] + org[:, 2]
    tp[:, 3] = torch.cos(yaw / 2); tp[:, 6] = torch.sin(yaw / 2)
    self.table.write_mocap_pose_to_sim(tp, env_ids=env_ids)

  def _update_command(self, env_ids=None):
    lead = self._env.command_manager.get_term(self.cfg.leader)
    self.frame[:] = lead.time_steps
    self.clip[:] = torch.searchsorted(self.ends, self.frame, right=True).clamp(max=len(self.ends) - 1)
    self.metrics["bottle_err"][:] = (self.bottle.data.root_link_pos_w - self.target_pos_w).norm(dim=-1)

  def _update_metrics(self):
    pass


# --------------------------------------------------------------------------- helpers shared by obs / rewards

def body_joint_ids(env, robot):
  r = env.scene[robot]
  key = f"_bj_{robot}"
  if not hasattr(env, key):
    order = [n for n in r.joint_names if "_hand_" not in n]
    setattr(env, key, torch.tensor([r.joint_names.index(n) for n in order], device=env.device))
    setattr(env, f"_hj_{robot}", torch.tensor([r.joint_names.index(n) for n in HAND_ACT], device=env.device))
    setattr(env, f"_ps_{robot}", torch.tensor(r.find_sites(("left_hand_palm_site", "right_hand_palm_site"),
                                                           preserve_order=True)[0], device=env.device))
  return getattr(env, key)


def palm_pos_w(env, robot):
  body_joint_ids(env, robot)
  return env.scene[robot].data.site_pos_w[:, getattr(env, f"_ps_{robot}")]   # (E, 2, 3)


def bottle_surface_dist(env, p):
  """p (E, K, 3) points -> distance to the bottle cylinder surface (0 inside), (E, K)."""
  b = env.scene["bottle"].data
  c = b.root_link_pos_w[:, None]; q = b.root_link_quat_w[:, None].expand(-1, p.shape[1], -1)
  v = quat_apply_inverse(q.reshape(-1, 4), (p - c).reshape(-1, 3)).reshape(p.shape)
  rad = (v[..., :2].norm(dim=-1) - B_RADIUS).clamp(min=0)
  ax = (v[..., 2].abs() - B_HALF).clamp(min=0)
  return torch.sqrt(rad ** 2 + ax ** 2)


# --------------------------------------------------------------------------- observations

def tracker_full_state(env, robot="robot"):
  """The tracker's full_state for one robot, 29 body joints in the stock order."""
  r = env.scene[robot]; ids = body_joint_ids(env, robot); d = r.data
  return torch.cat([d.root_link_pos_w - env.scene.env_origins, d.root_link_quat_w, d.joint_pos[:, ids],
                    d.root_link_lin_vel_w, d.root_link_ang_vel_w, d.joint_vel[:, ids]], -1)


def tracker_goal(env, robot="robot", command_name="motion"):
  cmd = env.command_manager.get_term(command_name); ids = body_joint_ids(env, robot); m = cmd.motion
  view = SimpleNamespace(joint_pos=m.joint_pos[:, ids], joint_vel=m.joint_vel[:, ids], motion_ends=m.motion_ends,
                         root_pos_w=m.root_pos_w, root_quat_w=m.root_quat_w, time_step_total=m.time_step_total)
  content = motion_goal_window(view, cmd.time_steps)
  tp, tq = motion_anchor_window(view, cmd.time_steps)
  rel_pos, rel_ori = assemble_anchor_window(cmd.robot_anchor_pos_w, cmd.robot_anchor_quat_w,
                                            tp + env.scene.env_origins[:, None], tq)
  return torch.cat([content, rel_pos, rel_ori], -1)


def residual_obs(env):
  """Per robot: projected gravity, base ang vel, joint pos (41, rel default), joint vel (41, x0.1), palm->bottle
  vectors in the root frame (2x3), palm->bottle surface distance (2); shared: bottle pos/vel relative to the
  target, bottle up axis, grip schedule now and +0.4 s (2x2x2), carry phase, start/end offsets (4)."""
  bc = env.command_manager.get_term("bottle"); b = env.scene["bottle"].data
  out = []
  for rn in ROBOTS:
    r = env.scene[rn]; d = r.data
    qi = d.root_link_quat_w
    pp = palm_pos_w(env, rn)
    rel = b.root_link_pos_w[:, None] - pp
    rel_b = quat_apply_inverse(qi[:, None].expand(-1, 2, -1).reshape(-1, 4), rel.reshape(-1, 3)).reshape(-1, 6)
    out += [d.projected_gravity_b, d.root_link_ang_vel_b * 0.25, d.joint_pos - d.default_joint_pos,
            d.joint_vel * 0.1, rel_b, bottle_surface_dist(env, pp)]
    tgt_b = quat_apply_inverse(qi, bc.target_pos_w - d.root_link_pos_w)
    bot_b = quat_apply_inverse(qi, b.root_link_pos_w - d.root_link_pos_w)
    out += [tgt_b, bot_b]
  up = quat_apply(b.root_link_quat_w, torch.tensor([0.0, 0, 1], device=env.device).expand(env.num_envs, 3))
  out += [b.root_link_pos_w - bc.target_pos_w, b.root_link_lin_vel_w * 0.5, up,
          bc.grip_now.reshape(-1, 4), bc.grip_at(20).reshape(-1, 4), bc.phase[bc.frame, None],
          bc.off_s, bc.off_e, mdp.last_action(env)]
  return torch.cat(out, -1)


# --------------------------------------------------------------------------- rewards / terminations

def r_bottle_track(env, std=0.1):
  bc = env.command_manager.get_term("bottle")
  e = (env.scene["bottle"].data.root_link_pos_w - bc.target_pos_w).norm(dim=-1)
  return torch.exp(-(e / std) ** 2)


def r_palm_contact(env, std=0.04):
  """Each hand that should hold now or within 0.5 s (grip > 0.5): its palm near the bottle surface. A wide std
  gives the approach a gradient from far away; a narrow one rewards the actual contact."""
  bc = env.command_manager.get_term("bottle"); g = torch.maximum(bc.grip_now, bc.grip_at(25))
  tot = torch.zeros(env.num_envs, device=env.device); n = torch.zeros_like(tot)
  for k, rn in enumerate(ROBOTS):
    dist = bottle_surface_dist(env, palm_pos_w(env, rn))
    w = (g[:, k] > 0.5).float()
    tot += (w * torch.exp(-(dist / std) ** 2)).sum(-1); n += w.sum(-1)
  return torch.where(n > 0, tot / n.clamp(min=1), torch.zeros_like(tot))


def r_bottle_lift(env, h=0.10):
  """While the reference says someone holds the bottle: how far it is above its resting height on the table,
  saturating at h (10 cm). Pays for the bottle actually leaving the table, which bottle_track alone barely does
  near the start of a hold."""
  bc = env.command_manager.get_term("bottle")
  held = (bc.holder[bc.frame] >= 0).float()
  rise = env.scene["bottle"].data.root_link_pos_w[:, 2] - (bc.table_top_w + B_HALF)
  # only while a holding palm is on the bottle: dex3_v2 earned this by bumping the bottle up with an open hand
  return held * (rise / h).clamp(0, 1) * r_palm_contact(env, std=0.03)


def r_bottle_place(env, std=0.04):
  """After the last put-down (carry phase 1, nobody holds): the bottle at its goal spot, upright. Success needs it
  within 5 cm at the end; dex3_v4 carried it through takes 05 / 10 but set it down 9-10 cm off."""
  bc = env.command_manager.get_term("bottle")
  done = ((bc.phase[bc.frame] >= 1) & (bc.holder[bc.frame] < 0)).float()
  e = (env.scene["bottle"].data.root_link_pos_w - bc.target_pos_w).norm(dim=-1)
  return done * torch.exp(-(e / std) ** 2) * r_bottle_upright(env)


def r_bottle_upright(env):
  b = env.scene["bottle"].data
  up = quat_apply(b.root_link_quat_w, torch.tensor([0.0, 0, 1], device=env.device).expand(env.num_envs, 3))
  return up[:, 2].clamp(min=0)


def r_free_hand_clear(env):
  """Penalty: a hand that should NOT hold touching the bottle (pushes it around)."""
  bc = env.command_manager.get_term("bottle"); g = bc.grip_now; pen = torch.zeros(env.num_envs, device=env.device)
  for k, rn in enumerate(ROBOTS):
    dist = bottle_surface_dist(env, palm_pos_w(env, rn))
    pen += ((g[:, k] < 0.05).float() * (dist < 0.01).float()).sum(-1)
  return pen


def t_bad_state(env):
  """Simulation blew up (non-finite or absurd state): end the episode so the env resets. dex3_v6 crashed at
  iteration ~1,295 on a NaN observation (rsl_rl check_nan)."""
  bad = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  for n in (*ROBOTS, "bottle"):
    d = env.scene[n].data
    for x in (d.root_link_pos_w, d.root_link_lin_vel_w):
      bad |= ~torch.isfinite(x).all(-1) | (x.abs() > 1e3).any(-1)
  return bad


def t_bottle_lost(env, max_err=0.30):
  bc = env.command_manager.get_term("bottle"); b = env.scene["bottle"].data
  e = (b.root_link_pos_w - bc.target_pos_w).norm(dim=-1)
  fell = b.root_link_pos_w[:, 2] < bc.table_top_w - 0.15
  return (e > max_err) | fell


def r_residual_l2(env):
  a = env.extras.get("residual_raw")
  return (a ** 2).sum(-1) if a is not None else torch.zeros(env.num_envs, device=env.device)


# --------------------------------------------------------------------------- config

def handover_env_cfg(takes: list[str], data_dir: str, num_envs: int = 1024, play: bool = False,
                     fixed_offsets=None, max_offset: float = 0.08) -> ManagerBasedRlEnvCfg:
  cfg = gencoord_env_cfg(play=play)
  cfg.scene.num_envs = num_envs
  cfg.scene.env_spacing = 6.0
  cfg.scene.entities = {"robot": get_robot_cfg(), "robot2": get_robot_cfg(),
                        "bottle": EntityCfg(spec_fn=_bottle_spec), "table": EntityCfg(spec_fn=_table_spec)}
  cfg.scene.sensors = ()
  # more contacts: two robots with hands, a bottle and a table
  cfg.sim.nconmax, cfg.sim.njmax = 300, 1500   # stock: 35 / 250; both robots overlap in the compiled default pose

  mc = cfg.commands["motion"]
  mc.motion_file = [f"{data_dir}/{t}_C.npz" for t in takes]
  mc.sampling_mode = "start"; mc.pose_range = {}; mc.velocity_range = {}; mc.joint_position_range = (0.0, 0.0)
  mc2 = FollowerMotionCommandCfg(**{**{k: getattr(mc, k) for k in mc.__dataclass_fields__}, "entity_name": "robot2",
                                    "motion_file": [f"{data_dir}/{t}_H.npz" for t in takes], "leader": "motion"})
  cfg.commands["motion2"] = mc2
  cfg.commands["bottle"] = BottleCommandCfg(bottle_files=[f"{data_dir}/{t}_bottle.npz" for t in takes],
                                            start_offset=max_offset, end_offset=max_offset,
                                            fixed_offsets=fixed_offsets)

  scale = {k: v for k, v in G1_ACTION_SCALE.items()}
  ja = lambda e: JointPositionActionCfg(entity_name=e, actuator_names=TRACKER_ACTUATORS, preserve_order=True,
                                        scale=scale, use_default_offset=True)
  ha = lambda e: JointPositionActionCfg(entity_name=e, actuator_names=HAND_ACT, preserve_order=True, scale=1.0,
                                        use_default_offset=False)
  cfg.actions = {"joint_pos": ja("robot"), "joint_pos2": ja("robot2"), "hand": ha("robot"), "hand2": ha("robot2")}

  T = lambda f, **p: ObservationTermCfg(func=f, params=p) if p else ObservationTermCfg(func=f)
  G = lambda terms: ObservationGroupCfg(terms=terms, concatenate_terms=True, enable_corruption=False)
  cfg.observations = {
    "full_state": G({"s": T(tracker_full_state, robot="robot")}),
    "goal": G({"g": T(tracker_goal, robot="robot", command_name="motion")}),
    "full_state2": G({"s": T(tracker_full_state, robot="robot2")}),
    "goal2": G({"g": T(tracker_goal, robot="robot2", command_name="motion2")}),
    "policy": G({"o": T(residual_obs)}),
    "critic": G({"o": T(residual_obs)}),
  }
  cfg.events = {}

  R = lambda f, w, **p: RewardTermCfg(func=f, weight=w, params=p)
  rw = {}
  for rn, mn, sfx in (("robot", "motion", ""), ("robot2", "motion2", "2")):
    rw[f"body_pos{sfx}"] = R(tmdp.motion_relative_body_position_error_exp, 1.0, command_name=mn, std=0.3)
    rw[f"body_ori{sfx}"] = R(tmdp.motion_relative_body_orientation_error_exp, 0.5, command_name=mn, std=0.4)
    rw[f"root_pos{sfx}"] = R(tmdp.motion_global_anchor_position_error_exp, 0.5, command_name=mn, std=0.3)
  rw.update(bottle_track=R(r_bottle_track, 3.0, std=0.1), bottle_track_fine=R(r_bottle_track, 2.0, std=0.03),
            palm_contact=R(r_palm_contact, 3.0), palm_approach=R(r_palm_contact, 4.0, std=0.12), bottle_lift=R(r_bottle_lift, 3.0), bottle_place=R(r_bottle_place, 2.0), upright=R(r_bottle_upright, 0.5),
            free_hand_clear=R(r_free_hand_clear, -0.5), residual_l2=R(r_residual_l2, -0.02),
            action_rate=R(mdp.action_rate_l2, -0.005))
  cfg.rewards = rw

  TT = TerminationTermCfg
  cfg.terminations = {
    "time_out": TT(func=mdp.time_out, time_out=True),
    "motion_end": TT(func=tmdp.motion_end, time_out=True, params={"command_name": "motion"}),
    "anchor_pos": TT(func=tmdp.bad_anchor_pos_z_only, params={"command_name": "motion", "threshold": 0.25}),
    "anchor_pos2": TT(func=tmdp.bad_anchor_pos_z_only, params={"command_name": "motion2", "threshold": 0.25}),
    "bottle_lost": TT(func=t_bottle_lost, params={"max_err": 0.30}),
    "bad_state": TT(func=t_bad_state),
  }
  cfg.episode_length_s = 20.0 if not play else 1e9
  return cfg
