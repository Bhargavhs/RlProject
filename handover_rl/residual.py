"""Residual PPO on top of the frozen SuperMimic tracker, for the two-G1 bottle handover.

  smoke test (zero residual, the tracker alone with the new hands + bottle):
    cd supermimic && PYTHONPATH=.. uv run python ../handover_rl/residual.py smoke --tracker <run_dir> --takes take_05
  train:
    cd supermimic && PYTHONPATH=.. uv run python ../handover_rl/residual.py train --tracker <run_dir> --iters 6000

Action of the residual policy (58 = 2 robots x 29): per robot 17 arm/waist joints (radians, x ALPHA_BODY) and
12 finger joints (radians, x ALPHA_HAND, added to the grip schedule's closure). The frozen tracker drives all 29
body joints of both robots; at zero residual the robots move exactly as the tracker alone.
"""
from __future__ import annotations

import argparse, glob, json, os, time
from dataclasses import asdict

import numpy as np
import torch
from rsl_rl.env import VecEnv
from tensordict import TensorDict
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.config import RslRlOnPolicyRunnerCfg, RslRlModelCfg, RslRlPpoAlgorithmCfg
from mjlab.tasks.registry import load_env_cfg

import supermimic.tasks  # noqa: F401
from supermimic.representations import extract_actor_goal
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg, build_actor, build_world_model
from supermimic.tasks.task_spec import build_actor_obs_td

from handover_rl.env import HAND_ACT, RESID_JOINTS, ROBOTS, TRACKER_ACTUATORS, handover_env_cfg
from handover_rl.handsel import CLOSED, DATA_SUFFIX, HAND, HAND_DOF, HI, LO

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
DATA = f'{ROOT}/data/handover_rl{DATA_SUFFIX}'
ALPHA_BODY, ALPHA_HAND = 0.15, 0.5
N_BODY, N_HAND = len(RESID_JOINTS), len(HAND_ACT)
PER_ROBOT = N_BODY + N_HAND


class Tracker:
  """The frozen SuperMimic tracker, built against a 1-env stock G1 env (its own robot, joint order, sim context)."""

  def __init__(self, run_dir, device):
    cfg = load_env_cfg('SuperMimic-GenCoord-G1', play=True); cfg.scene.num_envs = 1
    cfg.commands['motion'].motion_file = sorted(glob.glob(f'{ROOT}/data/handover_motions/take_05_C.npz'))
    self.stock = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device))
    rc = self.rc = SuperMimicRunnerCfg()
    self.wm = build_world_model(rc, self.stock, device)
    self.wm.load_bundle(torch.load(f'{run_dir}/world_model.pt', map_location=device)); self.wm.dynamics.eval()
    self.actor = build_actor(rc, self.wm, device); self.actor.set_slot_mix({'motion': 1.0})
    self.actor.load_state_dict(torch.load(f'{run_dir}/actor.pt', map_location=device)); self.actor.eval()
    self.rep = self.wm.representation
    self.ctx = self.wm.sim_context.read(self.stock.unwrapped)[:1]
    names = list(self.stock.unwrapped.action_manager.get_term('joint_pos')._target_names)
    assert names == TRACKER_ACTUATORS, ('tracker action order differs', names)

  @torch.inference_mode()
  def __call__(self, full_state, goal):
    ctx = self.ctx.expand(full_state.shape[0], -1)
    r = self.rep.represent(full_state)
    s = self.rep.compute_actor_sensor(r, ctx)
    td = build_actor_obs_td({'motion': extract_actor_goal(goal)}, s.unsqueeze(1).repeat(1, self.rc.history_length, 1))
    return self.actor(td)


class ResidualVecEnv(VecEnv):
  def __init__(self, env: ManagerBasedRlEnv, tracker: Tracker):
    self.env, self.tracker = env, tracker
    self.num_envs = env.num_envs; self.device = torch.device(env.device)
    self.max_episode_length = env.max_episode_length
    self.num_actions = 2 * PER_ROBOT
    self.cfg = env.cfg
    jt = env.action_manager.get_term('joint_pos')
    scale = jt._scale if torch.is_tensor(jt._scale) else torch.full((29,), float(jt._scale), device=self.device)
    scale = scale.reshape(-1, 29)[0]
    self.body_idx = torch.tensor([TRACKER_ACTUATORS.index(j) for j in RESID_JOINTS], device=self.device)
    self.body_gain = ALPHA_BODY / scale[self.body_idx]        # residual (radians) -> raw tracker action units
    self.closed = torch.tensor([CLOSED[n] for n in HAND_ACT], device=self.device)
    self.hand_lo = torch.tensor([LO[n] for n in HAND_ACT], device=self.device)
    self.hand_hi = torch.tensor([HI[n] for n in HAND_ACT], device=self.device)
    self._obs, _ = env.reset()

  @property
  def unwrapped(self): return self.env

  @property
  def episode_length_buf(self): return self.env.episode_length_buf

  @episode_length_buf.setter
  def episode_length_buf(self, v): self.env.episode_length_buf = v

  def _td(self, o):
    return TensorDict({'policy': o['policy'], 'critic': o['critic']}, batch_size=[self.num_envs])

  def get_observations(self):
    return self._td(self._obs)

  def compose(self, residual):
    o = self._obs; n = self.num_envs
    base = self.tracker(torch.cat([o['full_state'], o['full_state2']]), torch.cat([o['goal'], o['goal2']]))
    base = base.reshape(2, n, -1)
    grip = self.env.command_manager.get_term('bottle').grip_now.clone()  # (E, robot, side)
    # close a hand only once its palm is at the bottle (full at <= 3 cm, open beyond 6 cm), so fingers don't sweep
    # the bottle off the table on the way in
    from handover_rl.env import bottle_surface_dist, palm_pos_w
    for k, rn in enumerate(ROBOTS):
      gap = bottle_surface_dist(self.env, palm_pos_w(self.env, rn))
      grip[:, k] *= ((0.06 - gap) / 0.03).clamp(0, 1)
    res = residual.clamp(-1, 1).reshape(n, 2, PER_ROBOT)
    acts = []
    for k in range(2):
      a = base[k].clone()
      a[:, self.body_idx] += res[:, k, :N_BODY] * self.body_gain
      w = grip[:, k].repeat_interleave(len(HAND_DOF), dim=1)             # left joints, then right joints
      h = (w * self.closed + ALPHA_HAND * res[:, k, N_BODY:]).clamp(self.hand_lo, self.hand_hi)
      acts.append((a, h))
    return torch.cat([acts[0][0], acts[1][0], acts[0][1], acts[1][1]], -1)

  def step(self, residual):
    full = self.compose(residual)
    self.env.extras['residual_raw'] = residual.clamp(-1, 1)
    obs, rew, term, trunc, extras = self.env.step(full)
    # a blown-up env (t_bad_state ends it) can still put NaNs in this step's obs / reward: zero them for PPO
    obs = {k: torch.nan_to_num(v, 0.0, 0.0, 0.0) for k, v in obs.items()} if isinstance(obs, dict) else obs
    rew = torch.nan_to_num(rew, 0.0, 0.0, 0.0)
    self._obs = obs
    extras['time_outs'] = trunc
    return self._td(obs), rew, (term | trunc).long(), extras

  def reset(self):
    self._obs, extras = self.env.reset(); return self._td(self._obs), extras

  def close(self): self.env.close()


def make(args, num_envs, play=False, fixed=None):
  takes = args.takes.split(',') if args.takes else sorted({os.path.basename(f)[:7] for f in glob.glob(f'{DATA}/take_*_bottle.npz')})
  cfg = handover_env_cfg(takes, DATA, num_envs=num_envs, play=play, fixed_offsets=fixed, max_offset=args.max_offset)
  env = ManagerBasedRlEnv(cfg=cfg, device='cuda:0')
  return ResidualVecEnv(env, Tracker(args.tracker, 'cuda:0')), takes


@torch.inference_mode()
def rollout_eval(venv, policy=None, steps=None):
  """Every env starts its clip at frame 0 (sampling_mode='start'); runs until each env's first done.
  Reports per env: survived frames, body-pos err per robot, bottle err, palm-surface dist while holding, success."""
  env = venv.env; n = venv.num_envs
  mc = env.command_manager.get_term('motion'); bc = env.command_manager.get_term('bottle')
  ends = mc.motion.motion_ends; starts = torch.cat([ends.new_zeros(1), ends[:-1]])
  lens = (ends - starts)
  _ri = torch.randint
  torch.randint = lambda high, size, device=None, **k: (torch.arange(size[0]) % high).to(device)
  obs, _ = venv.reset(); torch.randint = _ri
  clip = bc.clip.clone(); L = lens[clip]
  alive = torch.ones(n, dtype=torch.bool, device=venv.device); frames = torch.zeros(n, device=venv.device)
  acc = {k: torch.zeros(n, device=venv.device) for k in ('body', 'body2', 'bottle', 'palm', 'palm_n')}
  from handover_rl.env import bottle_surface_dist, palm_pos_w
  T = int(L.max()) if steps is None else steps
  final_err = torch.zeros(n, device=venv.device)
  for t in range(T):
    act = torch.zeros(n, venv.num_actions, device=venv.device) if policy is None else policy(obs)
    obs, _, done, _ = venv.step(act)
    d = done.bool(); live = alive & ~d
    if (alive & d).any() and n <= 16:
      tm = env.termination_manager
      why = {k: tm.get_term(k)[alive & d].nonzero().flatten().tolist() for k in tm.active_terms if tm.get_term(k)[alive & d].any()}
      print(f'  frame {t}: done {(alive & d).nonzero().flatten().tolist()} by {why}', flush=True)
    acc['body'][live] += env.command_manager.get_term('motion').metrics['error_body_pos'][live]
    acc['body2'][live] += env.command_manager.get_term('motion2').metrics['error_body_pos'][live]
    acc['bottle'][live] += bc.metrics['bottle_err'][live]
    g = bc.grip_now
    for k, rn in enumerate(ROBOTS):
      dist = bottle_surface_dist(env, palm_pos_w(env, rn)); w = (g[:, k] > 0.9).float()
      acc['palm'][live] += (dist * w).sum(-1)[live]; acc['palm_n'][live] += w.sum(-1)[live]
    final_err = torch.where(live, (env.scene['bottle'].data.root_link_pos_w - bc.target_pos_w).norm(dim=-1), final_err)
    frames[live] += 1
    alive &= ~d
    if not alive.any(): break
  k = frames.clamp(min=1)
  res = []
  for i in range(n):
    full = bool(frames[i] >= L[i] - 3)
    res.append(dict(clip=int(clip[i]), frames=int(frames[i]), of=int(L[i]), completed=full,
                    body_C_cm=float(acc['body'][i] / k[i] * 100), body_H_cm=float(acc['body2'][i] / k[i] * 100),
                    bottle_err_cm=float(acc['bottle'][i] / k[i] * 100),
                    palm_gap_cm=float(acc['palm'][i] / acc['palm_n'][i].clamp(min=1) * 100),
                    final_bottle_err_cm=float(final_err[i] * 100),
                    success=bool(full and final_err[i] < 0.05),
                    off=[*bc.off_s[i].tolist(), *bc.off_e[i].tolist()]))
  return res


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('mode', choices=['smoke', 'train', 'eval', 'render'])
  ap.add_argument('--tracker', required=True); ap.add_argument('--takes', default='')
  ap.add_argument('--num_envs', type=int, default=1024); ap.add_argument('--iters', type=int, default=6000)
  ap.add_argument('--max_offset', type=float, default=0.08); ap.add_argument('--run_name', default='handover_residual')
  ap.add_argument('--policy', default=None, help='eval: model_*.pt'); ap.add_argument('--offsets', default=None,
                                                                                   help='eval: sx,sy,ex,ey metres')
  ap.add_argument('--out', default=None)
  ap.add_argument('--init', default=None, help='train: start from this residual model_*.pt')
  a = ap.parse_args()

  if a.mode == 'render':
    render(a); return

  if a.mode in ('smoke', 'eval'):
    fixed = tuple(float(x) for x in a.offsets.split(',')) if a.offsets else (0.0, 0.0, 0.0, 0.0)
    venv, takes = make(a, num_envs=len(a.takes.split(',')) if a.takes else 11, play=True, fixed=fixed)
    pol = None
    if a.mode == 'eval':
      from rsl_rl.runners import OnPolicyRunner
      r = OnPolicyRunner(venv, train_cfg(a), None, 'cuda:0'); r.load(a.policy); pol = r.get_inference_policy('cuda:0')
    t0 = time.time(); res = rollout_eval(venv, pol)
    for t, r_ in zip(takes, res):
      r_['take'] = t
      print(f"{t}  {'OK  ' if r_['completed'] else 'FAIL'} {r_['frames']:4d}/{r_['of']:4d}  body C {r_['body_C_cm']:4.1f} H {r_['body_H_cm']:4.1f} cm"
            f"  bottle {r_['bottle_err_cm']:5.1f} cm (final {r_['final_bottle_err_cm']:5.1f})  palm gap {r_['palm_gap_cm']:4.1f} cm"
            f"  {'SUCCESS' if r_['success'] else ''}", flush=True)
    print(f"success {sum(r['success'] for r in res)}/{len(res)}; mean body C {np.mean([r['body_C_cm'] for r in res]):.1f} "
          f"H {np.mean([r['body_H_cm'] for r in res]):.1f} cm; {time.time() - t0:.0f} s")
    if a.out: json.dump(res, open(a.out, 'w'), indent=1)
    return

  from rsl_rl.runners import OnPolicyRunner
  venv, takes = make(a, num_envs=a.num_envs)
  log_dir = f'{ROOT}/supermimic/logs/handover_residual/{time.strftime("%Y-%m-%d_%H-%M-%S")}_{a.run_name}'
  os.makedirs(log_dir, exist_ok=True)
  json.dump(dict(vars(a), takes=takes, hand=HAND, alpha_body=ALPHA_BODY, alpha_hand=ALPHA_HAND), open(f'{log_dir}/args.json', 'w'), indent=1)
  runner = OnPolicyRunner(venv, train_cfg(a), log_dir, 'cuda:0')
  if a.init:   # warm start from an earlier residual policy (same observations / actions)
    runner.load(a.init, load_cfg={'actor': True, 'critic': True}); print('initialised from', a.init)
  else:
    zero_last_layer(runner)
  runner.learn(num_learning_iterations=a.iters, init_at_random_ep_len=True)


TABLE_OBJ = os.environ.get('HR_TABLE_OBJ', os.path.expanduser('~/rlproject_kjames/objects/rolling_table.obj'))
TABLE_H = 0.725   # scan height (m): the mesh spans z 0..0.725, x +-0.846, y +-0.375


def _with_table(e, bc, m):
  """Render-only model: the scanned rolling table at the take's pose (prep.py place_table) in place of the plain
  physics slab; the slab still does the physics (bottle and hands only)."""
  import mujoco
  if not os.path.exists(TABLE_OBJ): print('no table mesh at', TABLE_OBJ); return m
  sp = e.scene.spec.copy(); c = int(bc.clip[0])
  top = float(bc.table_top_w[0]); k = top / TABLE_H; yaw = float(bc.table_yaw[c])
  xy = (bc.table_c[c] + e.scene.env_origins[0, :2]).cpu().numpy()
  # the scan has 64 'o' parts and MuJoCo's OBJ reader keeps only the first one's faces: strip the part lines
  merged = '/tmp/hr_table_merged.obj'
  with open(TABLE_OBJ) as fi, open(merged, 'w') as fo:
    fo.writelines(l for l in fi if not l.startswith(('o ', 'g ', 'usemtl ', 'mtllib ', 's ')))
  sp.add_mesh(name='table_scan', file=merged, scale=[k, k, k])
  b = sp.worldbody.add_body(name='table_scan', pos=[xy[0], xy[1], top - TABLE_H * k], quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
  b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname='table_scan', contype=0, conaffinity=0, mass=0,
             density=0, rgba=[0.55, 0.45, 0.35, 1], group=1)
  for g in sp.geoms:
    if g.name and g.name.endswith('table_collision'): g.rgba = [0, 0, 0, 0]
  return sp.compile()


@torch.inference_mode()
def render(a, W=960, H=540, views=((90, -20), (0, -25)), fps=50):
  """One take, frame 0 to the end (or the first done), two views side by side; writes --out (mp4) with ffmpeg.
  Text: frame, holder phase, bottle error, palm gaps."""
  import mujoco, subprocess
  from PIL import Image, ImageDraw
  from handover_rl.env import bottle_surface_dist, palm_pos_w
  fixed = tuple(float(x) for x in a.offsets.split(',')) if a.offsets else (0.0, 0.0, 0.0, 0.0)
  venv, takes = make(a, 1, play=True, fixed=fixed)
  pol = None
  if a.policy:
    from rsl_rl.runners import OnPolicyRunner
    r = OnPolicyRunner(venv, train_cfg(a), None, 'cuda:0'); r.load(a.policy); pol = r.get_inference_policy('cuda:0')
  e = venv.env; bc = e.command_manager.get_term('bottle')
  obs, _ = venv.reset(); L = int(bc.ends[0]); m = e.sim.mj_model; d = mujoco.MjData(m)
  frames, info = [], []
  for t in range(L - 2):
    act = torch.zeros(1, venv.num_actions, device=venv.device) if pol is None else pol(obs)
    obs, _, done, _ = venv.step(act)
    frames.append((e.sim.data.qpos[0].cpu().numpy().copy(), e.sim.data.mocap_pos[0].cpu().numpy().copy(),
                   e.sim.data.mocap_quat[0].cpu().numpy().copy()))
    gaps = [bottle_surface_dist(e, palm_pos_w(e, rn))[0].cpu().numpy() for rn in ROBOTS]
    info.append((t, int(bc.holder[bc.frame[0]]), float(bc.metrics['bottle_err'][0]), gaps, bc.grip_now[0].cpu().numpy()))
    if done[0]: break
  m = _with_table(e, bc, m); d = mujoco.MjData(m)
  rnd = mujoco.Renderer(m, H, W)
  ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W * len(views)}x{H}',
                         '-r', str(fps), '-i', '-', '-pix_fmt', 'yuv420p', '-vcodec', 'libx264', '-crf', '20', a.out], stdin=subprocess.PIPE)
  bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'bottle/bottle')
  HOLD = {-1: 'on table', 0: 'C holds', 1: 'H holds', 2: 'C + H (pass)'}
  for q, (t, h, err, gaps, g) in zip(frames, info):
    d.qpos[:], d.mocap_pos[:], d.mocap_quat[:] = q; mujoco.mj_forward(m, d)
    imgs = []
    for az, el in views:
      cam = mujoco.MjvCamera(); cam.lookat[:] = d.xpos[bid] * 0.5 + np.r_[d.xpos[bid][:2], 0.6] * 0.5
      cam.distance, cam.azimuth, cam.elevation = 2.8, az, el
      rnd.update_scene(d, cam); imgs.append(rnd.render())
    im = Image.fromarray(np.concatenate(imgs, 1)); dr = ImageDraw.Draw(im)
    gtxt = '  '.join(f'{n} palm gap L {gp[0] * 100:4.1f} R {gp[1] * 100:4.1f} cm' + (' (grip)' if g[k].max() > 0.5 else '')
                     for k, (n, gp) in enumerate(zip('CH', gaps)))
    dr.rectangle([0, 0, W * len(views), 26], fill=(255, 255, 255))
    dr.text((8, 6), f'{takes[0]}  frame {t}  {HOLD.get(h, h)}  bottle err {err * 100:5.1f} cm   {gtxt}', fill=(0, 0, 0))
    ff.stdin.write(np.asarray(im).tobytes())
  ff.stdin.close(); ff.wait()
  print(a.out, len(frames), 'frames of', L, flush=True)


def train_cfg(a):
  c = RslRlOnPolicyRunnerCfg(
    num_steps_per_env=24, max_iterations=a.iters, save_interval=500, experiment_name='handover_residual',
    run_name=a.run_name, logger='tensorboard', obs_groups={'actor': ('policy',), 'critic': ('critic',)},
    actor=RslRlModelCfg(hidden_dims=(512, 256, 128), activation='elu', obs_normalization=True,
                        distribution_cfg={'class_name': 'GaussianDistribution', 'init_std': 0.3, 'std_type': 'scalar'}),
    critic=RslRlModelCfg(hidden_dims=(512, 256, 128), activation='elu', obs_normalization=True),
    algorithm=RslRlPpoAlgorithmCfg(learning_rate=3e-4, entropy_coef=0.003, num_mini_batches=4, num_learning_epochs=5),
    upload_model=False)
  d = asdict(c)
  for key in ('actor', 'critic'):   # rsl_rl 5's MLPModel takes no cnn / rnn options
    for opt in ('cnn_cfg', 'rnn_type', 'rnn_hidden_dim', 'rnn_num_layers'):
      d[key].pop(opt, None)
    if d[key].get('distribution_cfg') is None:
      d[key].pop('distribution_cfg', None)
  return d


def zero_last_layer(runner):
  """Start from 'no residual': the actor's mean output layer at zero."""
  for name in ('actor', 'policy'):
    m = getattr(runner.alg, name, None)
    if m is None: continue
    lin = [x for x in m.modules() if isinstance(x, torch.nn.Linear)]
    with torch.no_grad():
      lin[-1].weight.zero_(); lin[-1].bias.zero_()
    print('zeroed last layer of', name, lin[-1]); return
  print('WARNING: actor not found; residual starts random')


if __name__ == '__main__':
  main()
