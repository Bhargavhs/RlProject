"""G1 with primitive Inspire-like hands (no Inspire meshes exist on our machines).

Each hand: a palm box on the wrist_yaw_link, four one-hinge fingers (two fixed-bend capsules each) and a
two-hinge thumb = 6 actuated joints, like the Inspire's 6 motors. The rubber hand (visual mesh + its capsule)
is removed. Frame convention (G1 zero pose, arms forward): fingers along +x of wrist_yaw_link, thumb on +z,
palm facing the body midline (left -y, right +y). Fingers curl toward the palm.

Joint names: {side}_hand_{index,middle,ring,pinky,thumb_rot,thumb_bend}_joint. The 29 body joints keep their
names, but the hand joints sit inside the tree, so body-joint ORDER must always be taken by name (BODY_JOINTS).
"""
from __future__ import annotations

import mujoco
import numpy as np
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.asset_zoo.robots.unitree_g1 import g1_constants as G
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

FINGERS = ("index", "middle", "ring", "pinky")
HAND_DOF = FINGERS + ("thumb_rot", "thumb_bend")
HAND_JOINTS = tuple(f"{s}_hand_{n}_joint" for s in ("left", "right") for n in HAND_DOF)
# closed-grip joint targets (rad) for the reference closure the residual is added to
CLOSED = {"index": 1.25, "middle": 1.25, "ring": 1.25, "pinky": 1.25, "thumb_rot": 1.1, "thumb_bend": 0.6}
OPEN = {k: 0.0 for k in CLOSED}
RANGE = {"index": 1.6, "middle": 1.6, "ring": 1.6, "pinky": 1.6, "thumb_rot": 1.4, "thumb_bend": 1.0}

PALM_X0, PALM_LEN, PALM_W, PALM_T = 0.045, 0.085, 0.040, 0.012   # start along x, length, half-width (z), half-thickness
F_R, F_PROX, F_DIST, F_BEND = 0.0085, 0.045, 0.035, 0.45        # finger radius, segment lengths, fixed distal bend
M_PALM, M_FINGER, M_THUMB = 0.25, 0.03, 0.05


def _rot(axis, ang):
  q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, np.asarray(axis, float), ang); return q


def _add_hand(spec: mujoco.MjSpec, side: str) -> None:
  wrist = spec.body(f"{side}_wrist_yaw_link")
  for g in list(wrist.geoms):
    if g.name == f"{side}_hand_collision" or (g.meshname or "").endswith("rubber_hand"):
      spec.delete(g)
  n = -1.0 if side == "left" else 1.0          # palm normal along y
  curl = np.array([0.0, 0.0, n])                # +ang rotates +x toward the palm normal (n*y): about +z, x -> +y
  pal = wrist.add_body(name=f"{side}_hand_palm", pos=[PALM_X0 + PALM_LEN / 2, 0, 0])
  pal.add_geom(name=f"{side}_hand_palm_collision", type=mujoco.mjtGeom.mjGEOM_BOX,
               size=[PALM_LEN / 2, PALM_T, PALM_W], mass=M_PALM, rgba=[0.2, 0.2, 0.22, 1])
  pal.add_site(name=f"{side}_hand_palm_site", pos=[0.005, n * (PALM_T + 0.002), 0], size=[0.008, 0, 0])
  bend = np.array([np.cos(F_BEND), n * np.sin(F_BEND), 0.0])
  for i, f in enumerate(FINGERS):
    z = (0.75 - 0.5 * i) * PALM_W * 0.9
    b = pal.add_body(name=f"{side}_hand_{f}", pos=[PALM_LEN / 2, 0, z])
    b.add_joint(name=f"{side}_hand_{f}_joint", type=mujoco.mjtJoint.mjJNT_HINGE, axis=curl.tolist(),
                range=[0, RANGE[f]], damping=0.02, armature=0.001)
    tip = np.array([F_PROX, 0, 0]) + bend * F_DIST
    b.add_geom(name=f"{side}_hand_{f}_p_collision", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[F_R, 0, 0],
               fromto=[0, 0, 0, F_PROX, 0, 0], mass=M_FINGER * 0.6, rgba=[0.25, 0.25, 0.28, 1])
    b.add_geom(name=f"{side}_hand_{f}_d_collision", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[F_R * 0.9, 0, 0],
               fromto=[F_PROX, 0, 0, *tip], mass=M_FINGER * 0.4, rgba=[0.25, 0.25, 0.28, 1])
    b.add_site(name=f"{side}_hand_{f}_tip", pos=tip.tolist(), size=[0.006, 0, 0])
  # thumb: from the palm's +z edge on the palm side, pointing +z; thumb_rot swings it toward the palm normal
  # (opposition), thumb_bend curls it across the palm
  t0 = pal.add_body(name=f"{side}_hand_thumb_base", pos=[-PALM_LEN / 2 + 0.03, n * PALM_T, PALM_W])
  t0.add_joint(name=f"{side}_hand_thumb_rot_joint", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[-n, 0, 0],
               range=[0, RANGE["thumb_rot"]], damping=0.02, armature=0.001)
  t0.add_geom(name=f"{side}_hand_thumb_p_collision", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[F_R * 1.1, 0, 0],
              fromto=[0, 0, 0, 0.02, 0, 0.035], mass=M_THUMB * 0.6, rgba=[0.25, 0.25, 0.28, 1])
  t1 = t0.add_body(name=f"{side}_hand_thumb_tip_link", pos=[0.02, 0, 0.035])
  t1.add_joint(name=f"{side}_hand_thumb_bend_joint", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, n, 0],
               range=[0, RANGE["thumb_bend"]], damping=0.02, armature=0.001)
  t1.add_geom(name=f"{side}_hand_thumb_d_collision", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[F_R, 0, 0],
              fromto=[0, 0, 0, 0.035, 0, 0.0], mass=M_THUMB * 0.4, rgba=[0.25, 0.25, 0.28, 1])
  t1.add_site(name=f"{side}_hand_thumb_tip", pos=[0.035, 0, 0], size=[0.006, 0, 0])


def get_spec() -> mujoco.MjSpec:
  spec = G.get_spec()
  for s in ("left", "right"):
    _add_hand(spec, s)
  return spec


HAND_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=(r".*_hand_.*_joint",), stiffness=4.0, damping=0.15, effort_limit=2.0, armature=0.001)

# hand geoms: real friction (the body's non-foot geoms are condim 1 = frictionless)
# contype 4 / conaffinity 0: a hand touches only geoms whose conaffinity has bit 4 (the bottle and the table pads),
# never its own palm / fingers / arm, the floor or the other robot's body
HAND_COLLISION = CollisionCfg(geom_names_expr=(r".*_hand_.*_collision",), contype=4, conaffinity=0, condim=4,
                              priority=1, friction=(1.0, 0.02, 0.001),
                              disable_other_geoms=False)   # True would switch the body geoms off again
BODY_COLLISION = CollisionCfg(**{**G.FULL_COLLISION.__dict__,
                                 "geom_names_expr": (r"^(?!.*_hand_).*_collision$",)})


def get_robot_cfg() -> EntityCfg:
  return EntityCfg(
    init_state=G.KNEES_BENT_KEYFRAME,
    collisions=(BODY_COLLISION, HAND_COLLISION),
    spec_fn=get_spec,
    articulation=EntityArticulationInfoCfg(actuators=G.G1_ARTICULATION.actuators + (HAND_ACTUATOR,),
                                           soft_joint_pos_limit_factor=0.9),
  )
