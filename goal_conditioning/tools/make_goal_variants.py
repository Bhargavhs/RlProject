"""Start / goal variants of ONE handover demo (2026-12-06, goal-conditioned handover). Each variant is a full reference
clip pair (a0 giver, a1 receiver) in which the bottle starts at start + ds and is set down at goal + dg on the tabletop:
  bottle offset b(t) = ds until the lift, smoothstep ds -> 0 by the handover, 0 through the handover (the demo's own
  hand-to-hand exchange), smoothstep 0 -> dg by the set-down, dg after;
  each hand's wrist target = demo wrist + b(t) x its hold weight dilated by +-DIL s (approach / retreat ramps), keeping the
  demo wrist orientation; the arm (7 joints) + waist (3, heavily damped) are solved by damped least squares per frame.
Everything else (fingers, hold weights, legs, timing) is the demo's. Variants whose IK misses by > --max_err are dropped.
  python tools/make_goal_variants.py data/handover_insp_table take_06 data/handover_gc_t06 --n 120 --radius 0.10 --seed 0"""
import argparse, json, os, sys, numpy as np, mujoco
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from supermimic.robot import G1_JOINT_NAMES
from scipy.spatial.transform import Rotation as Rr
ap = argparse.ArgumentParser(); ap.add_argument('src'); ap.add_argument('take'); ap.add_argument('dst')
ap.add_argument('--n', type=int, default=120); ap.add_argument('--radius', type=float, default=0.10); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--dil', type=float, default=1.0); ap.add_argument('--max_err', type=float, default=0.01); ap.add_argument('--margin', type=float, default=0.06)
ap.add_argument('--no_ik', action='store_true', help='task-goal clips: keep the demo joints; write box_pos_demo (policy inputs) and rel_weight (approach/retreat ramps)')
ap.add_argument('--min_radius', type=float, default=0.0)
ap.add_argument('--start_clear', action='store_true', help='reject start offsets that bring the object closer to the giver hand (wrist and finger tips at frame 0) than in the demo (takes 08/10/11 grab within 15-23 frames; 2026-12-08)')
ap.add_argument('--setdown_ik', action='store_true', help='with --no_ik: IK the holding arm by the GOAL offset only, from the handover end '
                '(continuous: the offset is 0 there); before that the demo joints stay (task-goal v5)')
ap.add_argument('--grid', type=str, default='', help='"dx,dy;..." explicit (start dx dy, goal dx dy) list instead of sampling: "sx sy gx gy;..."')
a = ap.parse_args()
R = [dict(np.load(f'{a.src}/a{k}/{a.take}.npz', allow_pickle=True)) for k in (0, 1)]
T = len(R[0]['box_pos_w']); bz = R[0]['box_pos_w'][:, 2]; w0, w1 = R[0]['hand_weight'], R[1]['hand_weight']
lift = max(int(np.argmax(bz > bz[0] + 0.01)), int(np.argmax(w0.max(1) > 0.5)))  # take_09's bottle creeps up before the grasp
both = np.flatnonzero((w0.max(1) > 0.5) & (w1.max(1) > 0.5))
if not len(both): sys.exit(f'{a.take}: no frame where both robots hold the object (no hand-to-hand handover)')
h0, h1 = int(both[0]), int(both[-1])
place = int(h1 + np.argmax(bz[h1:] < bz[-1] + 0.01))
print(f'{a.take}: lift {lift}, handover {h0}-{h1}, set-down {place}, T {T}')
def ss(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)
t = np.arange(T, dtype=float)
ramp_in = ss((t - lift) / max(h0 - lift, 1)); ramp_out = ss((t - h1) / max(place - h1, 1))
def bottle_off(ds, dg): return ds[None] * (1 - ramp_in)[:, None] + dg[None] * ramp_out[:, None]
D = int(round(a.dil * 50))
def dilate(w):  # (T,) hold weight -> approach / retreat ramps of D frames
  out = w.copy()
  for s in range(1, D + 1):
    k = 1 - s / (D + 1); out[s:] = np.maximum(out[s:], k * w[:-s]); out[:-s] = np.maximum(out[:-s], k * w[s:])
  return out
# tabletop (static box 0): samples must keep the bottle inside it with a margin
S = R[0]['static_boxes']; top = S[0]; Rt = Rr.from_quat([top[4], top[5], top[6], top[3]]).as_matrix(); he = top[7:9]
def on_table(p): l = Rt.T @ (p - top[:3]); return np.all(np.abs(l[:2]) < he - a.margin)
m = mujoco.MjModel.from_xml_path(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data/g1_description/g1_29dof_inspire.xml')); d = mujoco.MjData(m)
QA = np.array([m.jnt_qposadr[m.joint(n).id] for n in G1_JOINT_NAMES]); QV = np.array([m.jnt_dofadr[m.joint(n).id] for n in G1_JOINT_NAMES])
WR = [m.body('left_wrist_yaw_link').id, m.body('right_wrist_yaw_link').id]
def arm_idx(side):
  names = [f'{side}_shoulder_pitch_joint', f'{side}_shoulder_roll_joint', f'{side}_shoulder_yaw_joint', f'{side}_elbow_joint',
           f'{side}_wrist_roll_joint', f'{side}_wrist_pitch_joint', f'{side}_wrist_yaw_joint']
  return [G1_JOINT_NAMES.index(n) for n in names]
WAIST = [G1_JOINT_NAMES.index(n) for n in ('waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint')]
LO = np.array([m.jnt_range[m.joint(n).id][0] for n in G1_JOINT_NAMES]); HI = np.array([m.jnt_range[m.joint(n).id][1] for n in G1_JOINT_NAMES])
def fk(r, f, q):
  d.qpos[:] = 0; d.qpos[:3] = r['body_pos_w'][f, 0]; d.qpos[3:7] = r['body_quat_w'][f, 0]; d.qpos[QA] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
def solve(r, q_demo, targets):
  """targets: {hand: (T, 3) wrist offset}; returns new joints (T, 29) and max position error (m)."""
  q = q_demo.copy(); err = 0.0; prev = None
  hands = [h for h, o in targets.items() if np.abs(o).max() > 1e-5]
  if not hands: return q, 0.0
  idx = sorted(set(sum((arm_idx('left' if h == 0 else 'right') for h in hands), [])) | set(WAIST))
  damp = np.array([1e-1 if j in WAIST else 1e-3 for j in idx])
  for f in range(T):
    off = {h: targets[h][f] for h in hands}
    if max(np.linalg.norm(o) for o in off.values()) < 1e-5: prev = None; continue
    fk(r, f, q_demo[f]); goal = {h: (d.xpos[WR[h]] + off[h], d.xmat[WR[h]].reshape(3, 3).copy()) for h in hands}
    x = (prev if prev is not None else q_demo[f]).copy()
    for it in range(30):
      fk(r, f, x); J, e = [], []
      for h in hands:
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv)); mujoco.mj_jacBody(m, d, jp, jr, WR[h])
        pe = goal[h][0] - d.xpos[WR[h]]; Rc = d.xmat[WR[h]].reshape(3, 3)
        re = Rr.from_matrix(goal[h][1] @ Rc.T).as_rotvec()
        J += [jp[:, QV[idx]], 0.3 * jr[:, QV[idx]]]; e += [pe, 0.3 * re]
      J, e = np.vstack(J), np.concatenate(e)
      dq = np.linalg.solve(J.T @ J + np.diag(damp), J.T @ e + damp * 0)
      # pull the waist back toward the demo (it only helps when the arm alone can't reach)
      x[idx] = np.clip(x[idx] + dq, LO[idx], HI[idx]); x[WAIST] += 0.05 * (q_demo[f][WAIST] - x[WAIST])
      if np.abs(dq).max() < 1e-5: break
    fk(r, f, x); err = max(err, max(np.linalg.norm(goal[h][0] - d.xpos[WR[h]]) for h in hands)); q[f] = x; prev = x
  return q, err
def hand_pts(r, f):  # giver (a0) wrist + 15 cm along the hand, both sides, at frame f
  fk(r, f, r['joint_pos'][f]); P = []
  for w in WR: P += [d.xpos[w].copy(), d.xpos[w] + d.xmat[w].reshape(3, 3)[:, 0] * 0.15]
  return np.array(P)
HP = hand_pts(R[0], 0)
def clearance(ds):  # smallest xy distance from the giver hand points to the object axis at its (moved) start
  return float(np.min(np.linalg.norm(HP[:, :2] - (R[0]['box_pos_w'][0][:2] + ds[:2]), axis=1)))
C0 = clearance(np.zeros(3))
if a.start_clear: print(f'{a.take}: giver hand starts {C0*100:.1f} cm from the object axis; moved starts must keep that')
rng = np.random.default_rng(a.seed)
p0, p1 = R[0]['box_pos_w'][0].copy(), R[0]['box_pos_w'][-1].copy()
def sample_disc(rad):
  r_, th = rad * np.sqrt(rng.random()), 2 * np.pi * rng.random(); return np.array([r_ * np.cos(th), r_ * np.sin(th), 0.0])
pairs = []
if a.grid:
  for s in a.grid.split(';'):
    v = [float(x) for x in s.split()]; pairs.append((np.array([v[0], v[1], 0.0]), np.array([v[2], v[3], 0.0])))
else:
  pairs.append((np.zeros(3), np.zeros(3)))  # the demo itself
  while len(pairs) < a.n:
    ds, dg = sample_disc(a.radius), sample_disc(a.radius)
    if max(np.linalg.norm(ds), np.linalg.norm(dg)) < a.min_radius: continue
    if a.start_clear and clearance(ds) < C0 - 0.005: continue
    if on_table(p0 + ds) and on_table(p1 + dg): pairs.append((ds, dg))
os.makedirs(f'{a.dst}/a0', exist_ok=True); os.makedirs(f'{a.dst}/a1', exist_ok=True)
meta, kept = [], 0
for i, (ds, dg) in enumerate(pairs):
  b = bottle_off(ds, dg); name = f'{a.take}_g{i:03d}'; errs = []; outs = []
  for k in (0, 1):
    r = R[k]; wd = np.stack([dilate(r['hand_weight'][:, h]) for h in (0, 1)], -1)
    if a.no_ik and a.setdown_ik:
      bg = dg[None] * ramp_out[:, None]  # zero up to the handover end
      q, e = solve(r, r['joint_pos'], {h: bg * wd[:, h:h + 1] for h in (0, 1)})
    elif a.no_ik:
      q, e = r['joint_pos'], 0.0
    else:
      q, e = solve(r, r['joint_pos'], {h: b * wd[:, h:h + 1] for h in (0, 1)})
    errs.append(e)
    o = dict(r); o['joint_pos'] = q.astype(r['joint_pos'].dtype); o['box_pos_w'] = (r['box_pos_w'] + b).astype(r['box_pos_w'].dtype)
    if a.no_ik:
      o['box_pos_demo'] = r['box_pos_w'].copy(); o['rel_weight'] = wd.astype(np.float32)
    outs.append(o)
  ok = max(errs) <= a.max_err
  meta.append(dict(name=name, start=[round(float(x), 4) for x in ds[:2]], goal=[round(float(x), 4) for x in dg[:2]], ik_err_cm=[round(e * 100, 2) for e in errs], kept=bool(ok)))
  print(f'{name}: start {np.round(ds[:2]*100,1)} goal {np.round(dg[:2]*100,1)} cm, IK err giver {errs[0]*100:.2f} receiver {errs[1]*100:.2f} cm {"ok" if ok else "DROPPED"}', flush=True)
  if ok:
    kept += 1
    for k in (0, 1): np.savez(f'{a.dst}/a{k}/{name}.npz', **outs[k])
json.dump(dict(src=a.src, take=a.take, events=dict(lift=lift, handover=[h0, h1], set_down=place), variants=meta), open(f'{a.dst}/variants.json', 'w'), indent=1)
print(f'kept {kept}/{len(pairs)} -> {a.dst}')
