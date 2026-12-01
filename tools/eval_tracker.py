"""Deterministic per-clip evaluation of a locally trained SuperMimic tracker (no wandb).
Every clip is played from its first frame in its own env until it ends or the robot fails (termination).
Run in the supermimic env:  cd supermimic && uv run python ../tools/eval_tracker.py --run_dir logs/SuperMimic-GenCoord-G1/<ts> --motions '../data/robot_carry_motions/take_*_[CH].npz'
Prints per clip: completed?, frames tracked, mean body-pos error (cm), mean joint-pos error (rad), anchor pos error (cm)."""
import argparse, glob, json, os, numpy as np, torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
import supermimic.tasks  # noqa: F401
from supermimic.representations import extract_actor_goal
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg, build_actor, build_world_model
from supermimic.tasks.task_spec import build_actor_obs_td

ap = argparse.ArgumentParser(); ap.add_argument('--run_dir', required=True); ap.add_argument('--motions', required=True)
ap.add_argument('--task', default='SuperMimic-GenCoord-G1'); ap.add_argument('--out', default=None); ap.add_argument('--dump', default=None); ap.add_argument('--bodies', default=None); ap.add_argument('--qpos', default=None)
a = ap.parse_args(); dev = 'cuda:0'
files = sorted(glob.glob(a.motions)); n = len(files)
cfg = load_env_cfg(a.task, play=True); cfg.scene.num_envs = n; cfg.commands['motion'].motion_file = files
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=dev)); rc = SuperMimicRunnerCfg()
wm = build_world_model(rc, env, dev); wm.load_bundle(torch.load(f'{a.run_dir}/world_model.pt', map_location=dev)); wm.dynamics.eval()
actor = build_actor(rc, wm, dev); actor.set_slot_mix({'motion': 1.0}); actor.load_state_dict(torch.load(f'{a.run_dir}/actor.pt', map_location=dev)); actor.eval()
rep = wm.representation; ctx = wm.sim_context.read(env.unwrapped)
cmd = env.unwrapped.command_manager.get_term('motion')
ends = cmd.motion.motion_ends.cpu().numpy(); starts = np.r_[0, ends[:-1]]; lens = ends - starts
_ri = torch.randint
torch.randint = lambda high, size, device=None, **k: (torch.arange(size[0]) % high).to(device)   # env i -> clip i
obs, _ = env.reset(); torch.randint = _ri
assert (cmd.time_steps.cpu().numpy() - starts <= 1).all(), (cmd.time_steps, starts)
alive = np.ones(n, bool); steps = np.zeros(n, int); acc = {k: np.zeros(n) for k in ('error_body_pos', 'error_joint_pos', 'error_anchor_pos', 'error_body_rot')}
T = int(lens.max()); rob = env.unwrapped.scene['robot']; DQ = []; BP = []; QP = []; org = env.unwrapped.scene.env_origins
for t in range(T):
    with torch.inference_mode():
        r = rep.represent(obs['full_state'])
        s = rep.compute_actor_sensor(r, ctx, sim_actor_obs=obs['actor'] if rc.actor_obs == 'proprio' else None)
        act = actor(build_actor_obs_td({'motion': extract_actor_goal(obs['goal'])}, s.unsqueeze(1).repeat(1, rc.history_length, 1)))
    obs, _, done, extras = env.step(act)
    d = done.cpu().numpy().astype(bool); ts = cmd.time_steps.cpu().numpy()
    live = alive & ~d
    DQ.append((rob.data.joint_pos - cmd.joint_pos).cpu().numpy())
    if a.qpos: QP.append(torch.cat([rob.data.root_link_pos_w - org, rob.data.root_link_quat_w, rob.data.joint_pos], -1).cpu().numpy().astype(np.float32))
    if a.bodies: BP.append((rob.data.body_link_pos_w - org[:, None]).cpu().numpy().astype(np.float32))
    for k in acc: acc[k][live] += cmd.metrics[k].cpu().numpy()[live]
    steps[live] += 1
    fin = alive & d
    alive &= ~d
    if not alive.any(): break
need = lens - 2   # frames a full playthrough steps through before motion_end
res = []
for i, f in enumerate(files):
    k = max(steps[i], 1); ok = steps[i] >= need[i] - 1
    res.append(dict(clip=os.path.basename(f)[:-4], done=bool(ok), frames=int(steps[i]), of=int(lens[i]),
                    body_pos_cm=acc['error_body_pos'][i] / k * 100, joint_pos=acc['error_joint_pos'][i] / k,
                    anchor_pos_cm=acc['error_anchor_pos'][i] / k * 100, body_rot=acc['error_body_rot'][i] / k))
    r_ = res[-1]; print(f"{r_['clip']:14s} {'OK  ' if ok else 'FAIL'} {r_['frames']:4d}/{r_['of']:4d}  body {r_['body_pos_cm']:5.1f} cm  joint {r_['joint_pos']:.3f}  anchor {r_['anchor_pos_cm']:5.1f} cm")
print(f'completed {sum(r["done"] for r in res)}/{n}; mean body-pos err {np.mean([r["body_pos_cm"] for r in res]):.1f} cm')
if a.dump: np.save(a.dump, np.stack(DQ))
if a.bodies: np.savez(a.bodies, pos=np.stack(BP), names=np.array(rob.body_names), clips=np.array([os.path.basename(f)[:-4] for f in files]), steps=steps, lens=lens)
if a.qpos: np.savez(a.qpos, qpos=np.stack(QP), joint_names=np.array(rob.joint_names), clips=np.array([os.path.basename(f)[:-4] for f in files]), steps=steps, lens=lens)
if a.out: json.dump(res, open(a.out, 'w'), indent=1)
