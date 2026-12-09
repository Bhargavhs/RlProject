"""G1 with Unitree Dex3 hands, grafted from Justin's model (assets/g1_29dof_dex3.xml) onto mjlab's G1.

The rubber hand is removed and each {side}_hand_palm_link subtree of the Dex3 model is attached to
{side}_wrist_yaw_link at the same mount (0.0415, +-0.003, 0). Only the Dex3 collision shapes are kept (palm box,
thumb boxes / capsule, finger capsules, renamed *_collision); the visual meshes are dropped, so no STL files
are needed. 7 joints per hand: thumb_0..2, index_0..1, middle_0..1.

Palm normal: left -y, right +y of the wrist frame (the fingers curl that way), as in hands.py.
"""
from __future__ import annotations

import os
import re

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.asset_zoo.robots.unitree_g1 import g1_constants as G
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

XML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "g1_29dof_dex3.xml")
SIDES = ("left", "right")
HAND_DOF = ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")
HAND_ACT = [f"{s}_hand_{n}_joint" for s in SIDES for n in HAND_DOF]
# closed cylinder grip (left side; the right side mirrors thumb_1/2 and the fingers): fingers curl toward the
# palm, the thumb rotates across and bends to oppose them. Tuned with tests/grasp_test.py.
_CLOSED_L = {"thumb_0": 0.0, "thumb_1": 0.6, "thumb_2": 1.2, "index_0": -1.0, "index_1": -1.1,
             "middle_0": -1.0, "middle_1": -1.1}
_MIRROR = {"thumb_0": 1, "thumb_1": -1, "thumb_2": -1, "index_0": -1, "index_1": -1, "middle_0": -1, "middle_1": -1}
CLOSED = {f"left_hand_{k}_joint": v for k, v in _CLOSED_L.items()}
CLOSED.update({f"right_hand_{k}_joint": v * _MIRROR[k] for k, v in _CLOSED_L.items()})
OPEN = {k: 0.0 for k in CLOSED}
MOUNT = {"left": [0.0415, 0.003, 0.0], "right": [0.0415, -0.003, 0.0]}


def _dex3_spec() -> mujoco.MjSpec:
  txt = open(XML).read()
  txt = re.sub(r"<mesh [^>]*/>", "", txt)                         # no STL meshes
  txt = re.sub(r"<geom [^>]*mesh=\"[^\"]*\"[^>]*/>", "", txt)     # drop visual / mesh geoms
  return mujoco.MjSpec.from_string(txt)


def _limits():
  m = _dex3_spec().compile()
  return {n: tuple(m.jnt_range[m.joint(n).id]) for n in HAND_ACT}


LIMITS = _limits()


def get_spec() -> mujoco.MjSpec:
  spec = G.get_spec()
  src = _dex3_spec()
  for s in SIDES:
    wrist = spec.body(f"{s}_wrist_yaw_link")
    for g in list(wrist.geoms):
      if g.name == f"{s}_hand_collision" or (g.meshname or "").endswith("rubber_hand"):
        spec.delete(g)
    for site in list(wrist.sites):
      if site.name == f"{s}_palm":
        spec.delete(site)
    frame = wrist.add_frame(pos=MOUNT[s])
    frame.attach_body(src.body(f"{s}_hand_palm_link"), "", "")
    n = -1.0 if s == "left" else 1.0
    spec.body(f"{s}_hand_palm_link").add_site(name=f"{s}_hand_palm_site", pos=[0.06, n * 0.023, 0.0],
                                              size=[0.008, 0, 0])
  for g in spec.geoms:
    if g.name and g.name.endswith("_col"):
      g.name = g.name[:-4] + "_collision"
  return spec


HAND_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=(r".*_hand_.*_joint",), stiffness=5.0, damping=0.2, effort_limit=1.4, armature=0.01)
HAND_COLLISION = CollisionCfg(geom_names_expr=(r".*_hand_.*_collision",), contype=4, conaffinity=0, condim=4,
                              priority=1, friction=(1.0, 0.02, 0.001), disable_other_geoms=False)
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
