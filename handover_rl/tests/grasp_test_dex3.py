"""One Dex3 hand on a mocap wrist next to a standing bottle: close, then lift 20 cm. Reports how far the bottle
rose. The wrist rides on actuated slide joints (x, y, z), not a mocap body: a teleported mocap hand has zero
velocity, so friction cannot carry the bottle. Run in the supermimic env:  cd supermimic && PYTHONPATH=.. uv run python ../handover_rl/tests/grasp_test_dex3.py"""
import itertools
import mujoco, numpy as np
from handover_rl import hands_dex3 as H
from handover_rl.env import B_RADIUS, B_HALF, B_MASS


def build(kp=5.0, frc=1.4, fric=1.0, closed=H.CLOSED):
    s = mujoco.MjSpec(); s.compiler.degree = False; s.option.timestep = 0.005
    s.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, .1], contype=8, conaffinity=8)
    w = s.worldbody.add_body(name='wrist')
    for k, ax in enumerate(([1, 0, 0], [0, 1, 0], [0, 0, 1])):
        j = w.add_joint(name=f'slide{k}', type=mujoco.mjtJoint.mjJNT_SLIDE, axis=ax, damping=50)
        a = s.add_actuator(name=f'slide{k}', target=f'slide{k}', trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.set_to_position(kp=5000, kv=200)
    w.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01, 0, 0], mass=1.0, contype=0, conaffinity=0)
    w.add_frame(pos=H.MOUNT['left']).attach_body(H._dex3_spec().body('left_hand_palm_link'), '', '')
    s.body('left_hand_palm_link').add_site(name='palm', pos=[0.06, -0.023, 0], size=[0.008, 0, 0])
    for g in s.geoms:
        if g.name and g.name.endswith('_col'): g.contype, g.conaffinity, g.condim, g.friction = 4, 0, 4, [fric, .02, .001]
    for n in H.HAND_ACT[:7]:
        a = s.add_actuator(name=n, target=n, trntype=mujoco.mjtTrn.mjTRN_JOINT); a.set_to_position(kp=kp)
        a.forcerange, a.forcelimited, a.ctrlrange, a.ctrllimited = [-frc, frc], True, list(H.LIMITS[n]), True
    b = s.worldbody.add_body(name='bottle', pos=[0, 0, B_HALF]); b.add_freejoint()
    b.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[B_RADIUS, B_HALF, 0], mass=B_MASS, contype=9,
               conaffinity=13, condim=4, friction=[fric, .02, .001])
    m = s.compile(); return m, np.array([closed[n] for n in H.HAND_ACT[:7]])
# actuator order: slide0..2 first, then the 7 fingers


def trial(m, tgt, dx=0.0, z=0.15, gap=0.005):
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    site = d.site('palm').xpos - d.xpos[m.body('wrist').id]   # palm site offset from the wrist (identity rotation)
    p0 = np.r_[-site[0] + dx, B_RADIUS + gap - site[1], z - site[2]]
    d.qpos[:3] = p0; d.ctrl[:3] = p0; mujoco.mj_forward(m, d)
    for t in range(700):
        d.ctrl[3:] = tgt * min(1, t / 150)
        d.ctrl[:3] = p0 + [0, 0, 0.2 * min(1, max(t - 250, 0) / 250)]
        mujoco.mj_step(m, d)
    bid = m.body('bottle').id
    up = d.xmat[bid].reshape(3, 3)[2, 2]
    return d.xpos[bid][2] - B_HALF, up


if __name__ == '__main__':
    for kw in (dict(), dict(kp=10), dict(fric=1.5)):
        m, tgt = build(**kw)
        for dx, z in itertools.product((-0.03, -0.015, 0.0, 0.015), (0.10, 0.15, 0.20)):
            lift, up = trial(m, tgt, dx, z)
            print(f'{kw} palm shift {dx:+.3f} height {z:.2f}: bottle rose {lift * 100:5.1f} cm of 20, upright {up:.2f}')
