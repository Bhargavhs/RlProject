import mujoco, numpy as np
from handover_rl import hands as Hd
from handover_rl.env import B_RADIUS, B_HALF, B_MASS
def build(kp=4.0, frc=2.0, fric=1.0, mass=B_MASS):
    s = mujoco.MjSpec(); s.option.timestep = 0.005; s.compiler.degree = False
    s.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, .1], contype=8, conaffinity=8)
    w = s.worldbody.add_body(name='left_wrist_yaw_link', mocap=True, pos=[0, 0, 0])
    Hd._add_hand(s, 'left')
    for g in s.geoms:
        if '_hand_' in (g.name or ''): g.contype, g.conaffinity, g.condim, g.friction = 4, 0, 4, [fric, .02, .001]
    for j in s.joints:
        if '_hand_' in j.name:
            a = s.add_actuator(name=j.name, target=j.name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
            a.set_to_position(kp=kp); a.forcerange = [-frc, frc]; a.forcelimited = True; a.ctrlrange = [0, 2]; a.ctrllimited = True
    b = s.worldbody.add_body(name='bottle', pos=[0, 0, B_HALF]); b.add_freejoint()
    b.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[B_RADIUS, B_HALF, 0], mass=mass, contype=9, conaffinity=13, condim=4, friction=[fric, .02, .001])
    return s.compile()
def trial(m, side_off=0.0, z=0.18, close=1.0):
    d = mujoco.MjData(m)
    # palm (local +x fingers, -y palm normal for the left hand): put the palm face on the bottle side, fingers horizontal
    # palm face is at local y = -(PALM_T+0.002) from palm body (x=PALM_X0+PALM_LEN/2) -> wrist origin so the face touches the surface
    px = Hd.PALM_X0 + Hd.PALM_LEN / 2
    # rotate wrist so palm normal (-y local) points to -x world... choose: wrist at world y=+R+PALM_T, palm normal -y world
    d.mocap_pos[0] = [-px + side_off, B_RADIUS + Hd.PALM_T + 0.004, z]; d.mocap_quat[0] = [1, 0, 0, 0]
    mujoco.mj_forward(m, d)
    names = [m.actuator(i).name for i in range(m.nu)]
    tgt = np.array([Hd.CLOSED[n.split('left_hand_')[1][:-6]] * close for n in names])
    for t in range(600):
        d.ctrl[:] = tgt * min(1, t / 100)
        if t > 200: d.mocap_pos[0][2] = z + 0.2 * min(1, (t - 200) / 200)
        mujoco.mj_step(m, d)
    bz = d.qpos[-7 + 2]
    return bz - B_HALF, d.ncon
for kw in (dict(kp=10, frc=5), dict(kp=10, frc=5, fric=1.5)):
    m = build(**kw)
    for so in (-0.02, -0.035, -0.05, -0.065):
        for cl in (1.0, 1.25):
            lift, nc = trial(m, side_off=so, z=0.18, close=cl)
            print(kw, 'finger base shift', so, 'close x', cl, '-> bottle lifted', round(lift * 100, 1), 'cm of 20 (contacts', nc, ')')
m = build(); d = mujoco.MjData(m)
px = Hd.PALM_X0 + Hd.PALM_LEN / 2
d.mocap_pos[0] = [-px, B_RADIUS + Hd.PALM_T + 0.004, 0.18]; mujoco.mj_forward(m, d)
print('curl axis', [m.jnt_axis[m.joint('left_hand_index_joint').id].tolist()])
for nm in ('left_hand_palm_collision', 'left_hand_index_d_collision'):
    g = m.geom(nm); print(nm, 'pos', d.geom_xpos[g.id].round(3), 'contype', g.contype, g.conaffinity)
names = [m.actuator(i).name for i in range(m.nu)]; print(names)
d.ctrl[:] = [Hd.CLOSED[n.split('left_hand_')[1][:-6]] for n in names]
for _ in range(200): mujoco.mj_step(m, d)
print('after close: index tip', d.site_xpos[m.site('left_hand_index_tip').id].round(3), 'qpos fingers', d.qpos[:6].round(2), 'ncon', d.ncon,
      [(m.geom(c.geom1).name, m.geom(c.geom2).name) for c in d.contact[:d.ncon]])
print('gain', m.actuator_gainprm[:2, :3], 'bias', m.actuator_biasprm[:2, :3], 'ctrlrange', m.actuator_ctrlrange[:2], 'force', d.actuator_force.round(3), 'jnt range', m.jnt_range[:2], 'limited', m.jnt_limited[:2])
print('qpos addr', [m.jnt_qposadr[m.joint(n).id] for n in names])
