"""N_max G1s and one box per environment (SM_AGENTS=N_max), same Isaac Lab 3 / Newton MuJoCo-Warp stack as env.py.

Resets put the take's active robots and the box on their references at the same frame. Reset noise is
one rigid xy/yaw transform of the whole group about the box (so an in-hand box stays in every hand),
plus small independent per-robot root and joint noise. Robots in slots the take doesn't use are parked
lying on the floor away from the scene with default PD targets (masked out of everything).

Objects: one rigid-body asset per distinct object of the motion library (``MultiMotion.objects``) in every env,
each with its own size and mass. An env's active object is its current take's; the others rest parked on the
floor away from the scene (at ``OBJ_PARK`` + (0, 3k, half_z)). ``state()`` returns the active object's pose and
velocity, so the state layout still holds one box. One object: the scene and behaviour of the one-box version.
"""

from __future__ import annotations

import math
import os

import torch
import warp as wp
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from newton import ModelFlags

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass, instantiate, replace

from .dimensions import DEX, NQ, NUM_AGENTS, XI_DIM
from .env import box_cfg
from .mdp import MAX_STEP_REWARD
from .motion import CONTROL_DT
from .multi import MultiMDP, MultiMotion, flatten_state
from .reset_sampling import update_bin_returns
from .robot import (DATA_DIR, G1_CFG, G1_JOINT_NAMES, HAND_ACT_HI, HAND_ACT_LO, HAND_ACT_NAMES, HAND_CLOSE_SIGN, HAND_ACTION_SCALE, HAND_JOINT_NAMES,
                    action_scale, hand_act_default_list, hand_full_from_act, hand_preshape_list)  # fmt: skip
from .rotations import mat_to_quat, quat_to_mat, so3_exp

NJ = len(G1_JOINT_NAMES)
PARK = (0.0, 30.0, 0.2)  # parked robot k at PARK + (3k, 0, 0), lying on its back
OBJ_PARK = (-30.0, 0.0)
RESET_OPEN = float(os.environ.get("SM_RESET_OPEN", "0.2"))  # rad: holding hands' actuated fingers start this much more open than the reference (DEX); 0.5 left the object unsupported at mid-hold resets (the reference squeezes 0.15 past first contact; Fable review)  # parked object k at (x, y + 3k, its half height), resting on the floor


def obj_names(n_obj: int) -> list[str]:
    """Scene asset names of the objects: ``box`` alone (the one-box scene), else ``box0`` .. ``box{K-1}``."""
    return ["box"] if n_obj == 1 else [f"box{k}" for k in range(n_obj)]


def obj_rest_z(obj: dict) -> float:
    """Height of the object frame when the object rests on the floor (a table: its lowest part box touches it)."""
    if obj["type"] == "table":
        return -min(p[2] - p[9] for p in obj["parts"])
    return float(obj["half_extents"][2])


def obj_park_pos(k: int, obj: dict) -> tuple[float, float, float]:
    return (OBJ_PARK[0], OBJ_PARK[1] + 3.0 * k, obj_rest_z(obj))


def table_usd(obj: dict) -> str:
    """One rigid body of box colliders (the table's parts, in the object = tabletop frame), written once per table."""
    import hashlib

    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    key = hashlib.md5(repr((obj["parts"], obj["mass"], OBJ_MU if DEX else 0.8)).encode()).hexdigest()[:10]
    path = os.path.join(DATA_DIR, "cache", f"table_{key}.usda")
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f".{os.getpid()}.usda"
    stage = Usd.Stage.CreateNew(tmp)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Table")
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(float(obj["mass"]))
    mu = OBJ_MU if DEX else 0.8
    mat = UsdShade.Material.Define(stage, "/Table/PhysicsMaterial")
    pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pm.CreateStaticFrictionAttr(mu), pm.CreateDynamicFrictionAttr(mu), pm.CreateRestitutionAttr(0.0)
    for k, p in enumerate(obj["parts"]):
        cube = UsdGeom.Cube.Define(stage, f"/Table/part{k}")
        cube.CreateSizeAttr(2.0)
        x = UsdGeom.XformCommonAPI(cube)
        x.SetTranslate(Gf.Vec3d(*p[0:3]))
        r = Gf.Rotation(Gf.Quatd(p[3], p[4], p[5], p[6])).Decompose(Gf.Vec3d.XAxis(), Gf.Vec3d.YAxis(), Gf.Vec3d.ZAxis())
        x.SetRotate(Gf.Vec3f(*r), UsdGeom.XformCommonAPI.RotationOrderXYZ)
        x.SetScale(Gf.Vec3f(*p[7:10]))
        cube.CreateDisplayColorAttr([Gf.Vec3f(0.78, 0.62, 0.42) if k == 0 else Gf.Vec3f(0.7, 0.7, 0.7)])
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
    stage.GetRootLayer().Save()
    os.replace(tmp, path)
    return path


# SM_OBJ_HULL (2026-12-06): npz {verts, faces, radius, half_height} of a convex hull in the cylinder's object frame (origin at
# mid-height, z = axis); the cylinder object is spawned with this collision shape. Its radius / height must match the reference.
OBJ_HULL = os.environ.get("SM_OBJ_HULL", "")


def hull_usd(obj: dict) -> str:
    """One rigid body with the hull mesh as a convex collider, written once per (hull, mass, friction)."""
    import hashlib

    import numpy as np
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade, Usd, Vt

    h = np.load(OBJ_HULL)
    r, hh = float(obj["half_extents"][0]), float(obj["half_extents"][2])
    assert abs(float(h["radius"]) - r) < 2e-3 and abs(float(h["half_height"]) - hh) < 2e-3, \
        f"hull {OBJ_HULL} (r {float(h['radius']):.4f}, hh {float(h['half_height']):.4f}) does not match the reference cylinder (r {r:.4f}, hh {hh:.4f})"
    mu = OBJ_MU if DEX else 0.8
    key = hashlib.md5(repr((OBJ_HULL, h["verts"].tobytes(), obj["mass"], mu)).encode()).hexdigest()[:10]
    path = os.path.join(DATA_DIR, "cache", f"hull_{key}.usda")
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f".{os.getpid()}.usda"
    stage = Usd.Stage.CreateNew(tmp)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Bottle")
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(float(obj["mass"]))
    mat = UsdShade.Material.Define(stage, "/Bottle/PhysicsMaterial")
    pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pm.CreateStaticFrictionAttr(mu), pm.CreateDynamicFrictionAttr(mu), pm.CreateRestitutionAttr(0.0)
    mesh = UsdGeom.Mesh.Define(stage, "/Bottle/hull")
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, v)) for v in h["verts"]]))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(h["faces"])))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([int(i) for i in h["faces"].reshape(-1)]))
    mesh.CreateDisplayColorAttr([Gf.Vec3f(0.35, 0.45, 0.15)])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
    stage.GetRootLayer().Save()
    os.replace(tmp, path)
    return path


def object_cfg(obj: dict, pos):
    if obj["type"] == "box":
        return box_cfg(obj["half_extents"], obj["mass"], pos=pos)
    if obj["type"] == "table":
        from isaaclab.assets import RigidObjectCfg

        return RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Box", spawn=sim_utils.UsdFileCfg(usd_path=table_usd(obj)),
                              init_state=RigidObjectCfg.InitialStateCfg(pos=pos))
    assert obj["type"] == "cylinder", f"object type {obj['type']} not supported"
    from isaaclab.assets import RigidObjectCfg

    from .env import BOX_CFG

    r, hh = float(obj["half_extents"][0]), float(obj["half_extents"][2])
    b = BOX_CFG.spawn
    if OBJ_HULL:  # scanned shape (tools/bottle_hull.py) instead of the cylinder; rewards keep the cylinder's axis symmetry
        return RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Box", spawn=sim_utils.UsdFileCfg(usd_path=hull_usd(obj), rigid_props=b.rigid_props,
                              mass_props=sim_utils.MassPropertiesCfg(mass=float(obj["mass"])), collision_props=b.collision_props),
                              init_state=RigidObjectCfg.InitialStateCfg(pos=pos))  # fmt: skip
    spawn = sim_utils.CylinderCfg(radius=r, height=2 * hh, axis="Z", rigid_props=b.rigid_props,
                                  mass_props=sim_utils.MassPropertiesCfg(mass=float(obj["mass"])), collision_props=b.collision_props,
                                  physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=OBJ_MU, dynamic_friction=OBJ_MU, friction_combine_mode="max")
                                  if DEX else b.physics_material, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.6, 0.6)))  # fmt: skip
    return RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Box", spawn=spawn, init_state=RigidObjectCfg.InitialStateCfg(pos=pos))


OBJ_MU = float(os.environ.get("SM_OBJ_MU", "1.5"))  # grasped-object friction with DEX hands (rubber finger pads)


def static_cfgs(static: torch.Tensor) -> dict:
    """Fixed collision boxes (no rigid body) per env: static (K, 10) = [pos, quat wxyz, half-extents] in the env frame."""
    out = {}
    for k, row in enumerate(static.tolist()):
        spawn = sim_utils.CuboidCfg(size=tuple(2 * h for h in row[7:10]), collision_props=sim_utils.CollisionPropertiesCfg(),
                                    physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.8),
                                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.6, 0.45, 0.3)))  # fmt: skip
        out[f"static{k}"] = AssetBaseCfg(prim_path=f"{{ENV_REGEX_NS}}/Static{k}", spawn=spawn,
                                         init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(row[0:3]), rot=tuple(row[4:7]) + (row[3],)))  # xyzw  # fmt: skip
    return out


def scene_cfg(n: int, num_envs: int, objects: list[dict], static: torch.Tensor | None = None) -> InteractiveSceneCfg:
    attrs = {"ground": AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg(usd_path=f"{DATA_DIR}/ground/default_ground_plane.usda"))}
    for k in range(n):
        attrs[f"robot{k}"] = replace(G1_CFG, prim_path=f"{{ENV_REGEX_NS}}/Robot{k}", init_state=replace(G1_CFG.init_state, pos=(0.0, 2.0 * k - (n - 1), 0.76)))
    if len(objects) == 1:  # the one-box scene, unchanged
        attrs["box"] = object_cfg(objects[0], pos=(0.0, 0.0, obj_rest_z(objects[0])))
    else:
        for k, (nm, obj) in enumerate(zip(obj_names(len(objects)), objects)):
            cfg = object_cfg(obj, pos=(0.0, 0.0, obj_rest_z(obj)) if k == 0 else obj_park_pos(k, obj))
            attrs[nm] = replace(cfg, prim_path=f"{{ENV_REGEX_NS}}/Box{k}")
    if static is not None and len(static):
        attrs.update(static_cfgs(static))
    cls = configclass(type("MultiSceneCfg", (InteractiveSceneCfg,), attrs))
    return cls(num_envs=num_envs, env_spacing=0.0, replicate_physics=True)


def make_sim(device: str, args, n: int = NUM_AGENTS, n_obj: int = 1, n_static: int = 0, n_parts: int = 0) -> SimulationContext:
    """n_obj: objects per env; each parked one adds a few floor contacts (box-plane: <= 4 points, 4 pyramidal rows each).
    DEX (finger links in contact), static colliders and the part boxes of compound objects (n_parts, a carried table) add contact rows."""
    extra = n_obj - 1
    per_robot_j, per_robot_c = (900, 240) if DEX else (600, 160)
    # rows / contacts budgeted per static collider. 2026-11-26: the 26-box rolling table of new_hand_over take_05 at 96 / 24
    # per box (njmax 4296 per env) ran out of GPU memory at 2048 envs on the first step; SM_STATIC_NJ / SM_STATIC_NCON lower it
    st_j, st_c = int(os.environ.get("SM_STATIC_NJ", "96")), int(os.environ.get("SM_STATIC_NCON", "24"))
    physics = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(njmax=per_robot_j * n + 64 * extra + st_j * n_static + 32 * n_parts, nconmax=per_robot_c * n + 16 * extra + st_c * n_static + 8 * n_parts, cone="elliptic" if DEX else "pyramidal", integrator="implicitfast",
                                   impratio=float(os.environ.get("SM_IMPRATIO", "10")) if DEX else 1.0,
                                   use_mujoco_contacts=True),  # DEX: elliptic cones + impratio stop grasped objects creeping out (CPU MuJoCo grasp tests, FEATS Feat 3)  # fmt: skip
        num_substeps=4,
    )
    return sim_utils.SimulationCfg(dt=CONTROL_DT, device=device, physics=physics)


def _yaw_rot(th: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(th), torch.sin(th)
    z, o = torch.zeros_like(th), torch.ones_like(th)
    return torch.stack((c, -s, z, s, c, z, z, z, o), -1).reshape(th.shape + (3, 3))


class MultiTrackingSim:
    def __init__(self, sim_cfg, num_envs: int, mm: MultiMotion, mmdp: MultiMDP, gamma: float = 0.99, eval_mode: bool = False,
                 max_episode_steps: int = 500, reset_noise: bool = True, psi_prob: float = 0.0, psi_cap: int = 16384):
        self.device = dev = sim_cfg.device
        # InterMimic-style physical state initialization (2026-11-16, Fable review): a fraction psi_prob of training resets
        # start from the policy's own good simulated states in contact phases (real grasp on the object) instead of the
        # reference pose with opened hands. Buffer filled in step(); PSI-started episodes don't update the bin returns.
        self.psi_prob, self.psi_cap = (psi_prob if not eval_mode else 0.0), psi_cap
        self.psi_buf, self.psi_n, self.psi_ptr = None, 0, 0
        self.psi_resets, self.all_resets = 0, 0
        assert self.psi_prob == 0 or mm.n_obj == 1, "PSI: single-object runs only for now"
        self.sim = SimulationContext(sim_cfg)
        m = mm.m
        self.NA = NA = mm.n_max
        # static colliders (table): one pose for all takes (fixed shapes can't follow per-env resets)
        st = mm.take_static
        if mm.n_static:
            assert bool((mm.take_n_static == mm.n_static).all()) and torch.allclose(st, st[:1].expand_as(st), atol=1e-4), \
                "static colliders must be identical in every take"
        self.has_static = mm.n_static > 0
        self.scene = instantiate(scene_cfg(NA, num_envs, mm.objects, st[0].cpu() if self.has_static else None))
        self.sim.reset()
        self.robots = [self.scene[f"robot{k}"] for k in range(NA)]
        self.n_obj = mm.n_obj
        self.objs = [self.scene[nm] for nm in obj_names(self.n_obj)]
        self.box = self.objs[0]
        self.obj_park_p = torch.tensor([obj_park_pos(k, o) for k, o in enumerate(mm.objects)], device=dev)  # (K, 3)
        self.oid = torch.zeros(num_envs, dtype=torch.long, device=dev)  # active object per env (its take's)
        names = list(self.robots[0].joint_names)
        assert sorted(names) == sorted(G1_JOINT_NAMES + HAND_JOINT_NAMES), names
        self.bj = torch.tensor([names.index(n) for n in G1_JOINT_NAMES], device=dev)
        self.hj = torch.tensor([names.index(n) for n in HAND_JOINT_NAMES], device=dev, dtype=torch.long)
        self.hand_q = torch.tensor(hand_preshape_list(), device=dev)
        if DEX:
            self.haj = torch.tensor([names.index(n) for n in HAND_ACT_NAMES], device=dev, dtype=torch.long)
            self.h_def = torch.tensor(hand_act_default_list(), device=dev)
            self.h_lo, self.h_hi = torch.tensor(HAND_ACT_LO, device=dev), torch.tensor(HAND_ACT_HI, device=dev)
            # reset opening along each joint's opening direction (-HAND_CLOSE_SIGN); Inspire thumb yaw / Dex3 thumb_0 stay
            self.open_mask = torch.tensor([float(x) for x in HAND_CLOSE_SIGN], device=dev)
        self.N = num_envs
        self.mm, self.m, self.mmdp, self.mdp, self.gamma = mm, m, mmdp, mmdp.mdp, gamma
        self.eval_mode = eval_mode
        self.max_episode_steps = max_episode_steps if not eval_mode else 10**9
        self.reset_noise = reset_noise and not eval_mode
        self.default_q = self.robots[0].data.default_joint_pos.torch[0, self.bj].clone()  # body joints (29)
        self.alpha = torch.tensor([action_scale(n) for n in G1_JOINT_NAMES], device=dev)
        self.default_qf = torch.cat((self.default_q, self.h_def)) if DEX else self.default_q  # NQ: placeholder / state default
        self.torso_ids = [r.find_bodies("torso_link")[0][0] for r in self.robots]
        c, s = math.cos(-math.pi / 4), math.sin(-math.pi / 4)  # pitch -90 deg: lying on the back
        self.park_quat = torch.tensor([c, 0.0, s, 0.0], device=dev)
        self.park_p = torch.tensor(PARK, device=dev) + torch.tensor([3.0, 0.0, 0.0], device=dev) * torch.arange(NA, device=dev).unsqueeze(-1)  # (N_max, 3)
        self.park_R = quat_to_mat(self.park_quat).expand(NA, 3, 3)

        # sim context per robot: xi = [friction, joint offsets (29), torso com offset (3)] x N_max
        self.xi = torch.zeros(self.N, NA * XI_DIM, device=dev)
        mgr = self.sim.backend_manager
        model = mgr.get_model()
        self._mu_views = [wp.to_torch(r._root_view.get_attribute("shape_material_mu", model)[:, 0]) for r in self.robots]
        shape_body = wp.to_torch(model.shape_body)
        wp.to_torch(model.shape_material_mu)[shape_body < 0] = 0.3 if not eval_mode else 1.0
        for i, r in enumerate(self.robots):
            o = i * XI_DIM
            if eval_mode:
                self.xi[:, o] = 1.0
            else:
                self.xi[:, o] = torch.empty(self.N, device=dev).uniform_(0.3, 1.2)
                com = torch.stack((torch.empty(self.N, device=dev).uniform_(-0.025, 0.025), torch.empty(self.N, device=dev).uniform_(-0.05, 0.05),
                                   torch.empty(self.N, device=dev).uniform_(-0.05, 0.05)), -1)  # fmt: skip
                self.xi[:, o + 30 : o + 33] = com
                default_com = r.data.body_com_pose_b.torch[:, self.torso_ids[i], :3].clone()
                r.set_coms_index(coms=(default_com + com).unsqueeze(1), body_ids=[self.torso_ids[i]])
            self._mu_views[i][:] = self.xi[:, o : o + 1]
        mgr.add_model_change(ModelFlags.SHAPE_PROPERTIES)

        self.f = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.ep_step = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.a_prev = torch.zeros(self.N, NA * NQ, device=dev)
        self.start_bin = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.ep_disc_ret = torch.zeros(self.N, device=dev)
        self.ep_ret = torch.zeros(self.N, device=dev)
        self.G_max = MAX_STEP_REWARD / (1 - gamma)
        nb = mm.nb0
        self.bin_G = torch.zeros(nb, device=dev)
        self.bin_w_avg = torch.full((nb,), 1.0 / nb, device=dev)
        self.done_eval = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.failed_eval = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.psi_started = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.reset(torch.arange(self.N, device=dev))

    @property
    def mask(self) -> torch.Tensor:
        return self.mm.mask(self.f)

    # ------------------------------------------------------------------ state
    def _pose(self, d):
        pose = d.root_link_pose_w.torch.clone()
        vel = d.root_link_vel_w.torch.clone()
        q = pose[:, 3:7]
        return pose[:, :3] - self.scene.env_origins, quat_to_mat(torch.cat((q[:, 3:4], q[:, :3]), -1)), vel[:, :3], vel[:, 3:6]

    def state(self):
        """Robots (N_envs, N_max, ·) + box. Slots inactive for the current take (mask of slot-0 frame ``self.f``, which
        both pre- and post-step states of ``step`` belong to) get a fixed placeholder instead of the parked robot's state."""
        rs = []
        jidx = torch.cat((self.bj, self.haj)) if DEX else self.bj
        for r in self.robots:
            rs.append(self._pose(r.data) + (r.data.joint_pos.torch[:, jidx].clone(), r.data.joint_vel.torch[:, jidx].clone()))
        rob = tuple(torch.stack(x, 1) for x in zip(*rs))
        act = self.mm.mask(self.f)  # (N_envs, N_max)
        ph = (self.park_p, self.park_R, torch.zeros(3, device=self.device), torch.zeros(3, device=self.device), self.default_qf,
              torch.zeros_like(self.default_qf))  # fmt: skip
        rob = tuple(torch.where(act.view(*act.shape, *([1] * (x.dim() - 2))), x, y) for x, y in zip(rob, ph))
        return rob + self._obj_state()

    def _obj_state(self):
        """Pose / velocity of each env's active object."""
        if self.n_obj == 1:
            return self._pose(self.box.data)
        out = self._pose(self.objs[0].data)
        for k in range(1, self.n_obj):
            sel = self.oid == k
            out = tuple(torch.where(sel.view(-1, *([1] * (x.dim() - 1))), x, y) for x, y in zip(self._pose(self.objs[k].data), out))
        return out

    # ------------------------------------------------------------------ reset
    def sample_frames(self, n: int):
        m, nb = self.m, self.mm.nb0
        soft = torch.softmax(-25.0 * self.bin_G / self.G_max, 0)
        self.bin_w_avg.mul_(0.999).add_(0.001 * soft)
        probs = 0.5 / nb + 0.4 * soft + 0.1 * self.bin_w_avg / self.bin_w_avg.sum()
        bins = torch.multinomial(probs, n, replacement=True)
        start = m.bin_start[bins]
        end = torch.minimum(start + 50, m.clip_end[m.bin_clip[bins]])
        f = start + (torch.rand(n, device=self.device) * (end - start).float()).long()
        # a clip whose length is 1 mod BIN_FRAMES has a last 1-frame bin at clip_end: f + 1 would leave the clip
        f = torch.minimum(f, m.clip_end[m.bin_clip[bins]] - 1)
        return f, bins

    def _write_robot(self, r, env_ids, p, R, v, w, q, qd):
        quat = mat_to_quat(R)
        pose = torch.cat((p + self.scene.env_origins[env_ids], quat[:, 1:4], quat[:, 0:1]), -1)
        r.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        r.write_root_link_velocity_to_sim_index(root_velocity=torch.cat((v, w), -1), env_ids=env_ids)
        if DEX:  # q, qd (n, 41): body | actuated fingers; the mimic finger joints follow their parents
            hq, hqd = hand_full_from_act(q[:, NJ:]).contiguous(), hand_full_from_act(qd[:, NJ:]).contiguous()
            q, qd = q[:, :NJ].contiguous(), qd[:, :NJ].contiguous()
        r.write_joint_position_to_sim_index(position=q, joint_ids=self.bj, env_ids=env_ids)
        r.write_joint_velocity_to_sim_index(velocity=qd, joint_ids=self.bj, env_ids=env_ids)
        r.set_joint_position_target_index(target=q, joint_ids=self.bj, env_ids=env_ids)
        if DEX:
            r.write_joint_position_to_sim_index(position=hq, joint_ids=self.hj, env_ids=env_ids)
            r.write_joint_velocity_to_sim_index(velocity=hqd, joint_ids=self.hj, env_ids=env_ids)
            r.set_joint_position_target_index(target=hq, joint_ids=self.hj, env_ids=env_ids)
        elif len(self.hj):
            hq = self.hand_q.expand(len(env_ids), -1).contiguous()
            r.write_joint_position_to_sim_index(position=hq, joint_ids=self.hj, env_ids=env_ids)
            r.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(hq), joint_ids=self.hj, env_ids=env_ids)
            r.set_joint_position_target_index(target=hq, joint_ids=self.hj, env_ids=env_ids)

    def reset(self, env_ids: torch.Tensor, frames: torch.Tensor | None = None):
        if len(env_ids) == 0:
            return
        n, dev, m = len(env_ids), self.device, self.m
        frames_given = frames is not None
        if frames is None:
            frames, bins = self.sample_frames(n)
        else:
            bins = m.frame_bin[frames]
        active = self.mm.mask(frames)  # (n, N_max)
        # one rigid xy / yaw transform of the whole group about the reference box
        c = m.box_p[frames].clone()
        if self.reset_noise and not self.has_static:  # (a fixed table can't follow a group transform)
            G = _yaw_rot(torch.empty(n, device=dev).uniform_(-0.2, 0.2))
            dxy = torch.cat((torch.empty(n, 2, device=dev).uniform_(-0.05, 0.05), torch.zeros(n, 1, device=dev)), -1)
        else:
            G = torch.eye(3, device=dev).expand(n, 3, 3)
            dxy = torch.zeros(n, 3, device=dev)
        rot = lambda x: (G @ x.unsqueeze(-1)).squeeze(-1)  # noqa: E731
        park_R = quat_to_mat(self.park_quat).expand(n, 3, 3)
        zeros3 = torch.zeros(n, 3, device=dev)
        for i, r in enumerate(self.robots):
            p, R, v, w, q, qd = (x.clone() for x in m.ref_state(frames + i * self.mm.off))
            p, R, v, w = c + dxy + rot(p - c), G @ R, rot(v), rot(w)
            if self.reset_noise:  # small independent noise (the grasp tolerates ~1-2 cm)
                p = p + torch.empty(n, 3, device=dev).uniform_(-0.01, 0.01)
                R = so3_exp(torch.empty(n, 3, device=dev).uniform_(-0.05, 0.05)) @ R
                v = v + torch.empty(n, 3, device=dev).uniform_(-0.2, 0.2)
                w = w + torch.empty(n, 3, device=dev).uniform_(-0.3, 0.3)
                q = q + torch.empty_like(q).uniform_(-0.05, 0.05)
            if DEX:  # holding hands start opened (the reference squeezes past contact: closed fingers would start inside the
                # object and eject it); their PD targets stay on the reference, so they close onto it in the first steps
                hw = self.m.hand_weight[frames + i * self.mm.off].clamp(0, 1)  # (n, 2) left, right
                op = hw.repeat_interleave((NQ - NJ) // 2, -1) * self.open_mask  # thumb yaw stays (opposition)
                q = torch.cat((q[:, :NJ], torch.minimum(torch.maximum(q[:, NJ:] - RESET_OPEN * op, self.h_lo), self.h_hi)), -1)
            q = torch.clamp(q, self.mdp.kin.q_lo, self.mdp.kin.q_hi)
            a = active[:, i : i + 1]
            park_p = torch.tensor(PARK, device=dev) + torch.tensor([3.0 * i, 0.0, 0.0], device=dev)
            p = torch.where(a, p, park_p)
            R = torch.where(a.unsqueeze(-1), R, park_R)
            v, w = torch.where(a, v, zeros3), torch.where(a, w, zeros3)
            q = torch.where(a, q, self.default_qf)
            qd = torch.where(a, qd, 0.0)
            self._write_robot(r, env_ids, p, R, v, w, q, qd)
            if not self.eval_mode:
                self.xi[env_ids, i * XI_DIM + 1 : i * XI_DIM + 30] = torch.empty(n, NJ, device=dev).uniform_(-0.01, 0.01)
        bR = G @ m.box_R[frames]
        bq = mat_to_quat(bR)
        bpose = torch.cat((c + dxy + self.scene.env_origins[env_ids], bq[:, 1:4], bq[:, 0:1]), -1)
        bvel = torch.cat((rot(m.box_v[frames]), rot(m.box_w[frames])), -1)
        if self.n_obj == 1:
            self.box.write_root_link_pose_to_sim_index(root_pose=bpose, env_ids=env_ids)
            self.box.write_root_link_velocity_to_sim_index(root_velocity=bvel, env_ids=env_ids)
        else:  # the take's object on its reference, every other object re-parked at rest (identity orientation, xyzw)
            oid = self.mm.obj_id(frames)
            self.oid[env_ids] = oid
            q_id = torch.tensor([0.0, 0.0, 0.0, 1.0], device=dev).expand(n, 4)
            for k, ob in enumerate(self.objs):
                sel = (oid == k).unsqueeze(-1)
                park = torch.cat((self.obj_park_p[k] + self.scene.env_origins[env_ids], q_id), -1)
                ob.write_root_link_pose_to_sim_index(root_pose=torch.where(sel, bpose, park), env_ids=env_ids)
                ob.write_root_link_velocity_to_sim_index(root_velocity=torch.where(sel, bvel, 0.0), env_ids=env_ids)
        self.psi_started[env_ids] = False
        explicit = frames_given
        self.all_resets += n
        if self.psi_prob > 0 and self.psi_n >= 512 and not explicit:
            pick = torch.rand(n, device=dev) < self.psi_prob
            if pick.any():
                ids_l = pick.nonzero().flatten()
                k = torch.randint(0, self.psi_n, (len(ids_l),), device=dev)
                B = {key: v[k] for key, v in self.psi_buf.items()}
                eids = env_ids[ids_l]
                for i, r in enumerate(self.robots):
                    self._write_robot(r, eids, B["p"][:, i], B["R"][:, i], B["v"][:, i], B["w"][:, i], B["q"][:, i], B["qd"][:, i])
                bq_ = mat_to_quat(B["bR"])
                bpose_ = torch.cat((B["bp"] + self.scene.env_origins[eids], bq_[:, 1:4], bq_[:, 0:1]), -1)
                bvel_ = torch.cat((B["bv"], B["bw"]), -1)
                ob = self.objs[0]
                self.psi_resets += len(ids_l)
                ob.write_root_link_pose_to_sim_index(root_pose=bpose_, env_ids=eids)
                ob.write_root_link_velocity_to_sim_index(root_velocity=bvel_, env_ids=eids)
                frames = frames.clone()
                frames[ids_l] = B["f"]
                bins = m.frame_bin[frames]
                self.psi_started[eids] = True
        self.f[env_ids] = frames
        self.ep_step[env_ids] = 0
        self.a_prev[env_ids] = 0.0
        self.start_bin[env_ids] = bins
        self.ep_disc_ret[env_ids] = 0.0
        self.ep_ret[env_ids] = 0.0
        self.scene.reset(env_ids)

    def _psi_insert(self, S1, f1, r, done, max_new: int = 64, min_steps: int = 10, min_rew: float | None = None):
        """Store good post-step states in contact phases: episode alive, >= min_steps in, reward >= min_rew x max."""
        if min_rew is None:  # fraction of the max per-step reward (a good policy averages ~0.8 over a whole take)
            min_rew = float(os.environ.get("SM_PSI_MINREW", "0.6"))
        hw = torch.stack([self.m.hand_weight[f1 + i * self.mm.off].amax(-1) for i in range(self.NA)], -1)  # (N, NA)
        contact = ((hw > 0.5) & self.mm.mask(f1)).any(-1)
        margin = (self.m.clip_end[self.m.clip_id[f1]] - f1) > 20  # no near-end states (they'd give 1-step episodes)
        ok = (~done) & (self.ep_step >= min_steps) & contact & margin & (r >= min_rew * MAX_STEP_REWARD)
        ids = ok.nonzero().flatten()
        if len(ids) == 0:
            return
        ids = ids[torch.randperm(len(ids), device=ids.device)[:max_new]]
        p, R, v, w, q, qd = S1[:6]
        bp, bR, bv, bw = S1[6:10]
        new = {"p": p[ids], "R": R[ids], "v": v[ids], "w": w[ids], "q": q[ids], "qd": qd[ids],
               "bp": bp[ids], "bR": bR[ids], "bv": bv[ids], "bw": bw[ids], "f": f1[ids]}  # fmt: skip
        if self.psi_buf is None:
            self.psi_buf = {k: torch.zeros((self.psi_cap,) + v.shape[1:], dtype=v.dtype, device=v.device) for k, v in new.items()}
        k = len(ids)
        slots = (self.psi_ptr + torch.arange(k, device=ids.device)) % self.psi_cap
        for key, v in new.items():
            self.psi_buf[key][slots] = v
        self.psi_ptr = int((self.psi_ptr + k) % self.psi_cap)
        self.psi_n = min(self.psi_cap, self.psi_n + k)

    def psi_clear(self):
        """Drop the PSI buffer (e.g. after a termination threshold change: stored states were valid under the old ones)."""
        self.psi_n, self.psi_ptr = 0, 0

    def psi_stats(self) -> tuple[int, float]:
        """(buffer size, fraction of resets since the last call that started from the buffer)."""
        frac = self.psi_resets / max(self.all_resets, 1)
        self.psi_resets, self.all_resets = 0, 0
        return self.psi_n, frac

    # ------------------------------------------------------------------ step
    def step(self, a: torch.Tensor) -> dict:
        """a: joint actions (N_envs, N_max*NQ) (DEX: 29 body | 12 actuated fingers per agent); padded agents' actions are
        zeroed (default PD targets)."""
        S = self.state()
        f, xi, a_prev, ep_step = self.f.clone(), self.xi.clone(), self.a_prev.clone(), self.ep_step.clone()
        a = torch.where(self.mm.mask(f).repeat_interleave(NQ, -1), a, 0.0)
        for i, r in enumerate(self.robots):
            o = i * XI_DIM
            ai = a[:, i * NQ : (i + 1) * NQ]
            target = self.default_q + xi[:, o + 1 : o + 30] + self.alpha * ai[:, :NJ]
            r.set_joint_position_target_index(target=target, joint_ids=self.bj)
            if DEX:
                ht = torch.clamp(self.h_def + HAND_ACTION_SCALE * ai[:, NJ:], self.h_lo, self.h_hi)
                r.set_joint_position_target_index(target=hand_full_from_act(ht).contiguous(), joint_ids=self.hj)
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        self.scene.update(CONTROL_DT)
        S1 = self.state()
        f1 = f + 1
        r, terms = self.mmdp.reward(S1, f1, a, a_prev, terms=True)
        term = self.mmdp.termination(S1, f1)
        if self.eval_mode:  # which check ended the episode (evaluate_multi.py logs it)
            self.term_reasons = {k: (v.detach(), x.detach()) for k, (v, x) in self.mmdp.termination_reasons(S1, f1).items()}
            self.term_frame = f1
        clip_end = self.m.clip_end[self.m.clip_id[f]]
        timeout = (f1 >= clip_end) | (ep_step + 1 >= self.max_episode_steps)
        done = term | timeout
        out = {"s": flatten_state(S), "a": a.clone(), "a_prev": a_prev, "f": f, "s1": flatten_state(S1), "r": r, "term": term,
               "done": done, "ep_step": ep_step, "xi": xi, "terms": terms}  # fmt: skip
        self.ep_disc_ret += (self.gamma ** ep_step.float()) * r
        self.ep_ret += r
        self.f = f1
        self.ep_step = ep_step + 1
        self.a_prev = a.clone()
        if self.eval_mode:
            self.failed_eval |= term & ~self.done_eval
            self.done_eval |= done
            return out
        if self.psi_prob > 0:
            self._psi_insert(S1, f1, r, done)
        ids = done.nonzero(as_tuple=False).squeeze(-1)
        if len(ids) > 0:
            T = self.ep_step[ids].float()
            boot = torch.where(term[ids], 0.0, (self.gamma**T) * (self.ep_ret[ids] / T) / (1 - self.gamma))
            ref_ids = ids[~self.psi_started[ids]]  # PSI starts are easy: keep them out of the reset-difficulty statistics
            ref_m = ~self.psi_started[ids]
            update_bin_returns(self.bin_G, self.start_bin[ref_ids], (self.ep_disc_ret[ids] + boot)[ref_m])
            out["ep_len"] = T
            out["ep_ret_norm"] = self.ep_ret[ids] / (T * MAX_STEP_REWARD)
            self.reset(ids)
        return out
