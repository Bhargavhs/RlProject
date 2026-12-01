"""Automatic Inspire power-grasp synthesis for a cylinder (the fallback when the ego hand estimate is unreliable).

For each side and radius: the G1+Inspire MJCF (all joints 0) gets a static cylinder laid against the palm
(axis along the knuckle line, the side touching the palm collision box at `gap`), then each actuated finger is
closed (mimic couplings applied) until its collision geoms first touch the cylinder; the thumb is opposed
(yaw = thumb_yaw) and its pitch closed the same way. A small `squeeze` is added past first contact so the PD
targets press into the object. Output: per side, per radius, q (6,) = [thumb_yaw, thumb_pitch, index, middle,
ring, pinky] plus the palm-frame cylinder placement, as JSON. Reasoning-based (no paper).

Usage: .venv_mj/bin/python grasp_synth.py --mjcf <g1_29dof_inspire.xml> --radii 0.025 0.03 0.035 0.04 --out grasp_table.json
"""
import argparse, json
import numpy as np
import mujoco

ACT = ['thumb_proximal_yaw_joint', 'thumb_proximal_pitch_joint', 'index_proximal_joint', 'middle_proximal_joint',
       'ring_proximal_joint', 'pinky_proximal_joint']
MIMIC = {'thumb_intermediate_joint': ('thumb_proximal_pitch_joint', 1.6), 'thumb_distal_joint': ('thumb_proximal_pitch_joint', 2.4),
         **{f'{f}_intermediate_joint': (f'{f}_proximal_joint', 1.0) for f in ('index', 'middle', 'ring', 'pinky')}}
HI = {'thumb_proximal_yaw_joint': 1.3, 'thumb_proximal_pitch_joint': 0.6, **{f'{f}_proximal_joint': 1.7 for f in ('index', 'middle', 'ring', 'pinky')}}


def build(mjcf, S, center, axis, r, half_len):
    spec = mujoco.MjSpec.from_file(mjcf)
    z = np.array([0, 0, 1.0]); a = axis / np.linalg.norm(axis)
    v = np.cross(z, a); c = z @ a
    if np.linalg.norm(v) < 1e-8: quat = [1, 0, 0, 0]
    else:
        ang = np.arctan2(np.linalg.norm(v), c); v = v / np.linalg.norm(v)
        quat = [np.cos(ang / 2), *(np.sin(ang / 2) * v)]
    b = spec.worldbody.add_body(name='obj', pos=center.tolist(), quat=quat)
    b.add_geom(name='obj_geom', type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[r, half_len, 0], contype=1, conaffinity=1)
    m = spec.compile(); return m, mujoco.MjData(m)


def set_q(m, d, S, q):
    d.qpos[:] = 0
    if m.nq >= 7 and m.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE: d.qpos[3] = 1.0; d.qpos[2] = 1.0
    for n, v in q.items():
        d.qpos[m.jnt_qposadr[m.joint(f'{S}_{n}').id]] = v
    for n, (src, k) in MIMIC.items():
        d.qpos[m.jnt_qposadr[m.joint(f'{S}_{n}').id]] = k * q.get(src, 0.0)
    mujoco.mj_kinematics(m, d); mujoco.mj_collision(m, d)


def geoms_of(m, prefix):
    out = []
    for g in range(m.ngeom):
        bn = m.body(m.geom_bodyid[g]).name
        if bn.startswith(prefix) and m.geom_contype[g] | m.geom_conaffinity[g]: out.append(g)
    return out


def min_dist(m, d, gs, og, cap=0.1):
    ft = np.zeros(6)
    return min(mujoco.mj_geomDistance(m, d, g, og, cap, ft) for g in gs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mjcf', required=True); ap.add_argument('--radii', type=float, nargs='+', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--gap', type=float, default=0.002)
    ap.add_argument('--squeeze', type=float, default=0.15, help='rad past first contact'); ap.add_argument('--thumb_yaw', type=float, default=1.1)
    a = ap.parse_args()
    res = {}
    for S in ('L', 'R'):
        m0 = mujoco.MjModel.from_xml_path(a.mjcf); d0 = mujoco.MjData(m0)
        set_q(m0, d0, S, {})
        P = lambda b: d0.xpos[m0.body(f'{S}_{b}').id].copy()
        kn = P('pinky_proximal') - P('index_proximal')
        base = d0.xpos[m0.body(f'{S}_hand_base_link').id]
        # curl direction: index tip motion when flexing
        def tip(qv):
            set_q(m0, d0, S, {'index_proximal_joint': qv}); return d0.xpos[m0.body(f'{S}_index_intermediate').id].copy()
        t0, t1 = tip(0.0), tip(0.8); set_q(m0, d0, S, {})
        n = t1 - t0; n -= (n @ kn) / (kn @ kn) * kn; n /= np.linalg.norm(n)   # palm normal (toward the grasp side)
        mid = 0.5 * (P('index_proximal') + P('pinky_proximal'))
        palm_c = 0.85 * mid + 0.15 * base  # just behind the knuckle line (power grasp on the proximal phalanges)
        res[S] = {}
        for r in a.radii:
            # slide the cylinder along n until it clears the palm collision geoms by `gap`
            palm_gs = geoms_of(m0, f'{S}_hand_base')
            off = r + 0.05
            for _ in range(40):
                m, d = build(a.mjcf, S, palm_c + off * n, kn, r, 0.12); set_q(m, d, S, {})
                og = m.geom('obj_geom').id; dist = min_dist(m, d, geoms_of(m, f'{S}_hand_base'), og)
                if abs(dist - a.gap) < 5e-4: break
                off -= (dist - a.gap)
            q = {}
            for j in ACT[2:]:
                f = j.split('_')[0]; gs = geoms_of(m, f'{S}_{f}')
                qc = HI[j]
                for qv in np.linspace(0, HI[j], 171):
                    set_q(m, d, S, {j: qv})
                    if min_dist(m, d, gs, og) <= 0.0: qc = qv; break
                q[j] = float(min(qc + a.squeeze, HI[j]))
            gs = geoms_of(m, f'{S}_thumb')
            qy, qp = HI[ACT[0]], 0.0   # thumb: oppose (yaw up from 0) at a slight pitch until it touches; then pitch
            for qv in np.linspace(0, HI[ACT[0]], 131):
                set_q(m, d, S, {ACT[0]: qv, ACT[1]: 0.0})
                if min_dist(m, d, gs, og) <= 0.0: qy = qv; break
            else:
                for pv in np.linspace(0, HI[ACT[1]], 61):
                    set_q(m, d, S, {ACT[0]: qy, ACT[1]: pv})
                    if min_dist(m, d, gs, og) <= 0.0: qp = pv; break
            q[ACT[0]] = float(min(qy + a.squeeze * 0.5, HI[ACT[0]])); q[ACT[1]] = float(min(qp + a.squeeze * 0.3, HI[ACT[1]]))
            set_q(m, d, S, {})
            pen0 = min_dist(m, d, [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith(S + '_') and 'thumb' not in m.body(m.geom_bodyid[g]).name and g != og], og)
            # palm-frame placement (hand base link frame) for the retargeter
            bid = m.body(f'{S}_hand_base_link').id; Rb = d.xmat[bid].reshape(3, 3); pb = d.xpos[bid]
            res[S][f'{r:.4f}'] = dict(q=[q[j] for j in ACT], center_in_hand_base=(Rb.T @ (palm_c + off * n - pb)).tolist(),
                                      axis_in_hand_base=(Rb.T @ (kn / np.linalg.norm(kn))).tolist(),
                                      normal_in_hand_base=(Rb.T @ n).tolist(), open_clearance_m=float(pen0))
            side = 'left' if S == 'L' else 'right'; wid = m.body(f'{side}_wrist_yaw_link').id
            Rw = d.xmat[wid].reshape(3, 3); pw = d.xpos[wid]
            res[S][f'{r:.4f}'].update(center_in_wrist_yaw=(Rw.T @ (palm_c + off * n - pw)).tolist(),
                                      axis_in_wrist_yaw=(Rw.T @ (kn / np.linalg.norm(kn))).tolist(),
                                      normal_in_wrist_yaw=(Rw.T @ n).tolist())
            print(S, f'r={r:.3f}', 'q', np.round([q[j] for j in ACT], 3), 'open clearance', round(pen0, 4))
    json.dump(dict(order=ACT, radii=a.radii, gap=a.gap, squeeze=a.squeeze, table=res), open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
