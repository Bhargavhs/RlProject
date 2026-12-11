"""SuperMimic training for N G1s sharing one box (supermimic/multi.py): one shared policy run as one batch over
all agents, a factored shared world model, a per-agent critic of the joint return. Takes may have different
agent counts (padded to --n_max and masked). Same algorithm as train.py otherwise.

  python supermimic/train_multi.py --ref_dir data/carry_26_7_8 --takes take_01 --num_envs 2048 --log_dir logs/multi_take01

Several tasks (folders of takes, each with its own agent count and object) in one run, with the object descriptor:
  python supermimic/train_multi.py --task data/carry_26_7_8:take_01 --task data/humanoid_mimic_box --object_desc --log_dir logs/multi_joint
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=2048)
parser.add_argument("--iterations", type=int, default=320_000)
parser.add_argument("--buffer_steps", type=int, default=1000)
parser.add_argument("--utd", type=float, default=0.4, help="updates per vectorized simulator step")
parser.add_argument("--horizon", type=int, default=32)
parser.add_argument("--goal_frames", type=int, default=10)
parser.add_argument("--hist", type=int, default=10)
parser.add_argument("--wm_window", type=int, default=8)
parser.add_argument("--wm_batches", type=int, default=10)
parser.add_argument("--wm_batch", type=int, default=2048)
parser.add_argument("--pi_batch", type=int, default=4096)
parser.add_argument("--lr", type=float, default=2e-4)
parser.add_argument("--gamma", type=float, default=0.99)
parser.add_argument("--lam", type=float, default=0.95)
parser.add_argument("--action_noise", type=float, default=0.1)
parser.add_argument("--critic_epochs", type=int, default=5)
parser.add_argument("--critic_minibatches", type=int, default=4)
parser.add_argument("--no_critic", action="store_true")
parser.add_argument("--warmup_steps", type=int, default=64, help="sim steps before any update")
parser.add_argument("--wm_only_iters", type=int, default=500, help="world-model-only iterations at the start")
parser.add_argument("--lr_decay_iters", type=int, default=250_000)
parser.add_argument("--ckpt_every", type=int, default=2000)
parser.add_argument("--log_every", type=int, default=50)
parser.add_argument("--ref_dir", type=str, default=os.path.join(REPO, "data", "carry_26_7_8"), help="tools/retarget_carry.py output (a0/, a1/)")
parser.add_argument("--takes", nargs="*", default=None, help="subset of takes (default: all in ref_dir/a0)")
parser.add_argument("--task", action="append", default=None, metavar="DIR[:take1,take2,...]",
                    help="repeatable: a task folder and optional takes (default: all); replaces --ref_dir/--takes")
parser.add_argument("--object_desc", action="store_true", help="give the policy, critic and world model a per-take object descriptor")
parser.add_argument("--hand", type=str, default="inspire", choices=["rubber", "inspire", "dex3"], help="end effector (see robot.py)")
parser.add_argument("--psi", type=float, default=0.0, help="DEX: fraction of resets from the policy's own good contact-phase sim states (InterMimic PSI)")
parser.add_argument("--term_anneal", action="store_true",
                    help="DEX: tighten the object-tilt and contact-loss termination thresholds in steps over the first iterations "
                         "(from-scratch runs; terminations switched on at iteration 0 stalled run handover_take03_xy075)")
parser.add_argument("--dex_hands", action="store_true", help="the actuated finger joints (Inspire 12, Dex3 14) become actions / state / references (SM_DEX)")
parser.add_argument("--max_episode_steps", type=int, default=600)
parser.add_argument("--n_max", type=int, default=3, help="agent slots per env (0: the largest take); takes with fewer agents are padded")
parser.add_argument("--log_dir", type=str, default=os.path.join(REPO, "logs", "run"))
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--resume", type=str, default=None)
parser.add_argument("--pi_hold", type=int, default=500, help="resuming from a ckpt without critic: iterations the policy is held while the fresh critic trains")
parser.add_argument("--amp", type=str, default="bf16", choices=["none", "bf16"], help="autocast dtype for MLP matmuls")
add_launcher_args(parser)
args = parser.parse_args()
os.environ["SM_HAND"] = args.hand  # read by supermimic.dimensions at import
os.environ["SM_DEX"] = "1" if args.dex_hands else "0"
from supermimic.multi_tasks import max_agents, parse_task

TASKS = [parse_task(t) for t in args.task] if args.task else None
if not args.n_max:  # agent slots = the largest take (count a0, a1, ... dirs holding it)
    if TASKS:
        args.n_max = max_agents(TASKS)
    else:
        import glob as _g
        _names = [os.path.splitext(os.path.basename(f))[0] for f in _g.glob(os.path.join(args.ref_dir, "a0", "*.npz"))]
        _names = [n for n in _names if not args.takes or n in args.takes]
        args.n_max = max(sum(1 for k in range(64) if os.path.exists(os.path.join(args.ref_dir, f"a{k}", n + ".npz"))) for n in _names)
os.environ["SM_AGENTS"] = str(args.n_max)

import torch
import torch.nn as nn

from supermimic.dimensions import NS, NUM_AGENTS
from supermimic.buffer import ReplayBuffer
from supermimic.multi import (pad_goal_state, ACT_BIAS, FINGER_RESID, MultiCritic, MultiMDP, MultiMotion, MultiPolicy, MultiWorldModel, critic_in_dim, err_floor, joint,
                              normalize_xi_multi, obs_dim, unflatten_state)  # fmt: skip
from supermimic.multi_env import MultiTrackingSim, make_sim
from supermimic.kinematics import G1Kinematics
from supermimic.mdp import MDP
import supermimic.networks as networks
from supermimic.robot import default_q_full

NA = NUM_AGENTS
OD = args.object_desc
OBS_DIM = obs_dim(NA, OD)
normalize_xi = normalize_xi_multi

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.manual_seed(args.seed)
networks.AMP_DTYPE = torch.bfloat16 if args.amp == "bf16" else None
dev = "cuda:0"
os.makedirs(args.log_dir, exist_ok=True)
json.dump(vars(args), open(os.path.join(args.log_dir, "args.json"), "w"), indent=2)

kin = G1Kinematics(dev)
dm = MultiMotion(args.ref_dir, kin, dev, args.takes, n_max=NA, tasks=TASKS)
motion = dm.m
assert motion.has_box, "the carry references need a box"
mdp = MultiMDP(MDP(kin, motion, torch.tensor(default_q_full(), device=dev)), dm, obj_desc=OD)
if TASKS is None:
    print(f"multi: {dm.n_clips} takes {dm.names}, agents {dm.n_agents.tolist()} (N_max {NA}), {dm.off} frames per slot, "
          f"box {motion.box_half_extents} {motion.box_mass} kg", flush=True)
else:
    print(f"multi: {dm.n_clips} takes {dm.names}, agents {dm.n_agents.tolist()} (N_max {NA}), {dm.off} frames per slot, "
          f"objects {[(o['half_extents'], o['mass']) for o in dm.objects]}, take objects {dm.take_obj.tolist()}, object_desc {OD}", flush=True)
K, Hh, HZ = args.goal_frames, args.hist, args.horizon
GOAL_DIM = motion.goal_frame_dim * K
CRITIC_IN = critic_in_dim(GOAL_DIM, OD)

wm = MultiWorldModel(kin, obj_desc=OD).to(dev)
pi = MultiPolicy(GOAL_DIM, hist=Hh, obj_desc=OD).to(dev)
critic = MultiCritic(CRITIC_IN).to(dev)
opt_wm = torch.optim.Adam(wm.parameters(), lr=args.lr)
opt_pi = torch.optim.Adam(pi.parameters(), lr=args.lr, betas=(0.9, 0.95))
opt_v = torch.optim.Adam(critic.parameters(), lr=args.lr)
start_it, wall_offset, sim_steps = 0, 0.0, 0
PI_HOLD_UNTIL, CUR_IT = 0, [0]
if args.resume:
    ck = torch.load(args.resume, map_location="cpu")  # CPU, then dropped: a GPU copy kept for the whole run OOMs the 24 GB card on resume
    sd = pad_goal_state(ck["pi"], pi, K, motion.goal_frame_dim)
    wm.load_state_dict(ck["wm"]), pi.load_state_dict(sd)
    # a periodic ckpt_*.pt holds only wm + pi (no critic / optimizers): then the critic and Adam states start fresh and the
    # policy is held for --pi_hold iterations while the critic catches up (2026-12-06, resuming wm_insp_3takes_v1 at 18k)
    if "critic" in ck:
        critic.load_state_dict(ck["critic"])
    else:
        PI_HOLD_UNTIL = ck["iteration"] + args.pi_hold
        print(f"[resume] {args.resume}: no critic / optimizer states; fresh critic, policy held until it {PI_HOLD_UNTIL}", flush=True)
    opt_ck = {k: ck[k] for k in ("opt_wm", "opt_pi", "opt_v") if k in ck}  # loaded after the simulator's CUDA graph is captured (see below)
    start_it, wall_offset, sim_steps = ck["iteration"], ck["wall_time"], ck["sim_steps"]
    del ck


# per-component floors on the error normalization (pos, rot, lin vel, ang vel, q, qd increments)
ERR_FLOOR_R, ERR_FLOOR_B = err_floor(dev)


def desc_of(f):
    """Object descriptor of the takes of slot-0 frames f, or None without --object_desc."""
    return dm.desc(f) if OD else None


def _wm_rollout(s, a, xi, am, desc):
    """am (B, N): agent mask of the window's take; desc (B, ·) its object descriptor (or None)."""
    S = unflatten_state(s[:, 0])
    preds = []
    for j in range(args.wm_window):
        S = wm.step(S, a[:, j], normalize_xi(xi[:, j]), am, desc)
        preds.append(S)
    return tuple(torch.stack([P[i] for P in preds], 1) for i in range(NS))  # (B, k, ...)


def _wm_err(S_hat, s1, mask, am):
    """Mean squared normalized error over the active agents' and the box's components."""
    er, eb = wm.state_error(S_hat, unflatten_state(s1))  # (B, k, N, 70), (B, k, 12)
    er = ((er / torch.maximum(wm.out_norm.std(), ERR_FLOOR_R)) ** 2).sum(-1)
    eb = ((eb / torch.maximum(wm.box_out_norm.std(), ERR_FLOOR_B)) ** 2).sum(-1)
    amk = am.unsqueeze(1).expand_as(er)
    e = (torch.where(amk, er, 0.0).sum(-1) + eb) / (amk.float().sum(-1) * er.new_tensor(float(wm.out_norm.mean.numel())) + eb.new_tensor(12.0))
    return (e * mask).sum() / s1.shape[0], e[:, -1]


def _imag_step(S, o_hist, a_prev, f, xi, xi_n, g, am, desc):
    """o_hist (B*N, hist, obs) and g (B*N, goal) per agent; actions / states / frames joint (B, ...)."""
    a = joint(pi(o_hist, g), NA)
    if ACT_BIAS:
        a = a + mdp.finger_bias(f)
    S1 = wm.step(S, a, xi_n, am, desc)
    f1 = f + 1
    o1 = mdp.add_noise(mdp.obs(S1, a, xi, f1))
    o_hist = torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), 1)
    return S1, a, o_hist, f1, mdp.goal(f1, K)


def _reward_term(S, f, a, a_prev):
    return mdp.reward(S, f, a, a_prev), mdp.soft_termination(S, f)


def _critic_input(S, f, xi_n, g):
    return mdp.critic_input(S, f, xi_n, g)


wm_rollout = torch.compile(_wm_rollout)
wm_err = torch.compile(_wm_err)
imag_step = torch.compile(_imag_step)
reward_term = torch.compile(_reward_term)
critic_input_c = torch.compile(_critic_input)


def lr_at(it: int) -> float:
    if it >= args.lr_decay_iters:
        return args.lr * 0.03
    return args.lr * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * it / args.lr_decay_iters)))


def set_requires_grad(m: nn.Module, flag: bool):
    for p in m.parameters():
        p.requires_grad_(flag)


# ------------------------------------------------------------------------------------------------
WM_SKIPS = [0, 0]  # skipped non-finite steps: world model, critic


def wm_update():
    w = buffer.sample_windows(args.wm_batch, args.wm_window)
    am = dm.mask(w["f"][:, 0])
    S_hat = wm_rollout(w["s"], w["a"], w["xi"], am, desc_of(w["f"][:, 0]))
    loss, e_last = wm_err(S_hat, w["s1"], w["mask"], am)
    opt_wm.zero_grad(set_to_none=True)
    loss.backward()
    gn_wm = nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
    if torch.isfinite(loss) and torch.isfinite(gn_wm):  # skip a non-finite step: one NaN step left the world model NaN for good (2026-12-06)
        opt_wm.step()
    else:
        WM_SKIPS[0] += 1
    m = w["mask"][:, -1]
    return loss.detach() / args.wm_window, (e_last.detach() * m).sum() / m.sum().clamp(min=1)


def sample_valid_starts(B: int):
    starts, hists, n = [], [], 0
    while n < B:
        s, h = buffer.sample_starts(2 * B, Hh)
        f = s["f"]
        ok = f + HZ <= motion.clip_end[motion.clip_id[f]]
        idx = ok.nonzero(as_tuple=False).squeeze(-1)[: B - n]
        starts.append({k: v[idx] for k, v in s.items()}), hists.append({k: v[idx] for k, v in h.items()})
        n += len(idx)
    cat = lambda ds: {k: torch.cat([d[k] for d in ds]) for k in ds[0]}  # noqa: E731
    return cat(starts), cat(hists)


PROFILE = bool(int(os.environ.get("SM_PROFILE", "0")))


def policy_update():
    if PROFILE:
        torch.cuda.synchronize(); tq0 = time.time()
    s, h = sample_valid_starts(args.pi_batch)
    S = unflatten_state(s["s"])
    xi, f, a_prev = s["xi"], s["f"], s["a_prev"]
    xi_n = normalize_xi(xi)
    with torch.no_grad():
        o_hist = mdp.obs_hist(unflatten_state(h["s"]), h["a_prev"], h["xi"], h["f"])
    o_hist = mdp.add_noise(o_hist)
    set_requires_grad(wm, False)
    set_requires_grad(critic, False)
    B = args.pi_batch
    g0 = mdp.goal(f, K)
    g = g0
    S0 = S
    Ss, As, Aps, Fs, Gs = [], [], [], [], []
    am = dm.mask(f)  # fixed over the horizon (one take)
    desc = desc_of(f)  # likewise
    for t in range(HZ):
        Aps.append(a_prev)
        S, a_prev, o_hist, f, g = imag_step(S, o_hist, a_prev, f, xi, xi_n, g, am, desc)
        Ss.append(S), As.append(a_prev), Fs.append(f), Gs.append(g)
    flat = lambda xs: torch.stack(xs).flatten(0, 1)  # noqa: E731  (H*B, ...)
    S_all = tuple(flat([St[i] for St in Ss]) for i in range(NS))
    f_all = flat(Fs)
    r, d = reward_term(S_all, f_all, flat(As), flat(Aps))
    r, d = r.view(HZ, B), d.view(HZ, B)
    alive = torch.cumprod(1 - d, 0)  # c_{t+1}
    c_t = torch.cat((torch.ones(1, B, device=dev), alive[:-1]), 0)
    disc = args.gamma ** torch.arange(HZ, device=dev, dtype=torch.float32).unsqueeze(-1)
    J = (disc * c_t * r).sum(0)
    c = alive[-1]
    r_sum = (c_t * r).detach().sum(0)
    rews, dones = r.detach(), d.detach()
    if not args.no_critic:
        J = J + (args.gamma**HZ) * c * critic(_critic_input(S, f, xi_n, g), am)
    loss = -J.mean()
    if PROFILE:
        torch.cuda.synchronize(); tq1 = time.time()
    opt_pi.zero_grad(set_to_none=True)
    loss.backward()
    if PROFILE:
        torch.cuda.synchronize(); tq2 = time.time()
    gn = nn.utils.clip_grad_norm_(pi.parameters(), 1.0)
    nn.utils.clip_grad_value_(pi.parameters(), 0.1)
    if torch.isfinite(gn) and CUR_IT[0] >= PI_HOLD_UNTIL:
        opt_pi.step()
    set_requires_grad(wm, True)
    set_requires_grad(critic, True)
    # ---------------- critic: GAE(lambda) targets over the imagined transitions ----------------
    v_loss = torch.zeros(())
    if not args.no_critic:
        with torch.no_grad():
            S_c = tuple(torch.cat((S0[i].unsqueeze(0), torch.stack([St[i].detach() for St in Ss])), 0).flatten(0, 1) for i in range(NS))
            f_c = torch.cat((s["f"].unsqueeze(0), torch.stack(Fs)), 0).flatten()
            g_c = torch.stack([g0] + Gs).flatten(0, 1)  # (t, b, agent) rows
            xi_c = xi_n.unsqueeze(0).expand(HZ + 1, -1, -1).flatten(0, 1)
            X = critic_input_c(S_c, f_c, xi_c, g_c).view(HZ + 1, B, NA, -1)
            am_c = am.unsqueeze(0).expand(HZ + 1, B, NA)
        critic.norm.update(X[am_c])
        with torch.no_grad():
            V = critic(X, am_c)
            R = V[-1]
            targets = []
            for t in range(HZ - 1, -1, -1):
                R = rews[t] + args.gamma * (1 - dones[t]) * ((1 - args.lam) * V[t + 1] + args.lam * R)
                targets.append(R)
            targets = torch.stack(targets[::-1])  # (H, B)
        Xf, Mf, Yf = X[:-1].reshape(-1, NA, X.shape[-1]), am_c[:-1].reshape(-1, NA), targets.reshape(-1)
        n = Xf.shape[0]
        mb = n // args.critic_minibatches
        for _ in range(args.critic_epochs):
            perm = torch.randperm(n, device=dev)
            for i in range(args.critic_minibatches):
                idx = perm[i * mb : (i + 1) * mb]
                v_loss = ((critic(Xf[idx], Mf[idx]) - Yf[idx]) ** 2).mean()
                opt_v.zero_grad(set_to_none=True)
                v_loss.backward()
                gn_v = nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                if torch.isfinite(v_loss) and torch.isfinite(gn_v):
                    opt_v.step()
                else:
                    WM_SKIPS[1] += 1
    if PROFILE:
        torch.cuda.synchronize()
        print(f"[prof] imagine fwd {1e3*(tq1-tq0):.0f} ms | bwd {1e3*(tq2-tq1):.0f} ms | critic {1e3*(time.time()-tq2):.0f} ms", flush=True)
    return loss.detach(), v_loss.detach(), (r_sum / HZ / 0.1).mean(), gn.detach(), c.mean().detach()


# ------------------------------------------------------------------------------------------------
sim_cfg = make_sim(dev, args, NA, dm.n_obj, dm.n_static, sum(len(o.get("parts", ())) for o in dm.objects))
with launch_simulation(sim_cfg, args):
    env = MultiTrackingSim(sim_cfg, args.num_envs, dm, mdp, gamma=args.gamma, max_episode_steps=args.max_episode_steps, psi_prob=args.psi)
    buffer = ReplayBuffer(args.buffer_steps, args.num_envs, dev)
    obs_hist = torch.zeros(NA * args.num_envs, Hh, OBS_DIM, device=dev)  # per agent rows (env, slot), slot fastest

    @torch.no_grad()
    def collect(n_steps: int, stats: dict):
        global obs_hist, sim_steps
        for _ in range(n_steps):
            S = env.state()
            o = mdp.add_noise(mdp.obs(S, env.a_prev, env.xi, env.f))
            fresh = (env.ep_step == 0).repeat_interleave(NA)
            obs_hist = torch.where(fresh[:, None, None], o.unsqueeze(1).expand_as(obs_hist), torch.cat((obs_hist[:, 1:], o.unsqueeze(1)), 1))
            g = mdp.goal(env.f, K)
            am = env.mask
            pi.update_norms(o, g, am.flatten())
            a = joint(pi(obs_hist, g), NA)
            if ACT_BIAS:
                a = a + mdp.finger_bias(env.f)
            a = torch.clamp(a + args.action_noise * torch.randn_like(a), -20, 20)
            out = env.step(a)
            buffer.add(out)
            S0, S1 = unflatten_state(out["s"]), unflatten_state(out["s1"])
            amf = dm.mask(out["f"])
            ai, mi, bi = wm.raw_inputs(S0, out["a"], normalize_xi(out["xi"]), desc_of(out["f"]))
            wm.agent_norm.update(ai[amf]), wm.msg_norm.update(mi[amf]), wm.box_norm.update(bi)
            tr, tb = wm.targets(S0, S1)
            wm.out_norm.update(tr[amf]), wm.box_out_norm.update(tb)
            sim_steps += args.num_envs
            stats["r"].append(out["r"].mean() / 0.1)
            if "ep_len" in out:
                stats["ep_len"].append(out["ep_len"].mean())
                stats["ep_ret"].append(out["ep_ret_norm"].mean())
                stats["term"].append(out["term"].float().sum())
                stats["done"].append(out["done"].float().sum())

    stats = {"r": [], "ep_len": [], "ep_ret": [], "term": [], "done": []}
    if buffer.size < args.wm_window:
        collect(max(args.warmup_steps, args.wm_window), stats)
    if args.resume and opt_ck:  # Adam states on the GPU before the graph capture OOMed the 24 GB card on resume (dex3, 2048 envs)
        opt_wm.load_state_dict(opt_ck["opt_wm"]), opt_pi.load_state_dict(opt_ck["opt_pi"]), opt_v.load_state_dict(opt_ck["opt_v"])
        del opt_ck
    log_f = open(os.path.join(args.log_dir, "train_log.csv"), "a")
    if start_it == 0:
        log_f.write("iteration,wall_h,sim_steps,wm_loss,wm_err8,pi_loss,v_loss,imag_rew,pi_gradnorm,imag_survival,sim_rew,ep_len,ep_ret_norm,term_frac,it_per_s,lr\n")
    t_start = time.time() - wall_offset
    t_log = time.time()
    step_acc = 0.0
    agg = {"wm": [], "wm8": [], "pi": [], "v": [], "ir": [], "gn": [], "surv": []}
    # (start iteration, object tilt limit deg (None = off), contact-loss margin m). Few discrete steps: each one recompiles
    # the torch.compile'd reward / imagination functions once (the thresholds are python floats in mdp.cfg).
    TERM_STAGES = [(0, None, 0.20), (2000, 110.0, 0.15), (4000, 90.0, 0.11), (6000, 70.0, 0.08)]
    term_stage = -1
    for it in range(start_it, args.iterations):
        if args.term_anneal:
            k = max(i for i, st in enumerate(TERM_STAGES) if it >= st[0])
            if k != term_stage:
                term_stage = k
                _, tilt_deg, margin = TERM_STAGES[k]
                mdp.mdp.cfg.term_tilt_obj = -1.01 if tilt_deg is None else math.cos(math.radians(tilt_deg))
                mdp.mdp.cfg.term_contact = margin
                print(f"[term_anneal] it {it}: object tilt limit {tilt_deg} deg, contact-loss margin {margin} m", flush=True)
                if args.psi > 0 and it > start_it:
                    env.psi_clear()  # stored states were validated under the previous thresholds
        lr = lr_at(it)
        CUR_IT[0] = it
        for o in (opt_wm, opt_pi, opt_v):
            for gparam in o.param_groups:
                gparam["lr"] = lr
        step_acc += 1.0 / args.utd
        n = int(step_acc)
        step_acc -= n
        prof = PROFILE and it % 20 == 0 and it > args.wm_only_iters + 5
        if prof:
            torch.cuda.synchronize(); tp0 = time.time()
        collect(n, stats)
        if prof:
            torch.cuda.synchronize(); tp1 = time.time()
        for _ in range(args.wm_batches):
            l, e8 = wm_update()
        if prof:
            torch.cuda.synchronize(); tp2 = time.time()
        agg["wm"].append(l), agg["wm8"].append(e8)
        if it >= args.wm_only_iters:
            pl, vl, ir, gn, surv = policy_update()
            if prof:
                torch.cuda.synchronize(); tp3 = time.time()
                print(f"[prof] collect {1e3*(tp1-tp0):.0f} ms ({n} steps) | wm {1e3*(tp2-tp1):.0f} ms | policy+critic {1e3*(tp3-tp2):.0f} ms", flush=True)
            agg["pi"].append(pl), agg["v"].append(vl), agg["ir"].append(ir), agg["gn"].append(gn), agg["surv"].append(surv)
        if (it + 1) % args.log_every == 0:
            mean = lambda x: float(sum(float(v) for v in x) / max(len(x), 1))  # noqa: E731
            ips = args.log_every / (time.time() - t_log)
            t_log = time.time()
            wall_h = (time.time() - t_start) / 3600
            term_frac = float(sum(float(v) for v in stats["term"]) / max(sum(float(v) for v in stats["done"]), 1))
            row = [it + 1, wall_h, sim_steps, mean(agg["wm"]), mean(agg["wm8"]), mean(agg["pi"]), mean(agg["v"]), mean(agg["ir"]),
                   mean(agg["gn"]), mean(agg["surv"]), mean(stats["r"]), mean(stats["ep_len"]), mean(stats["ep_ret"]), term_frac, ips, lr]  # fmt: skip
            log_f.write(",".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in row) + "\n")
            log_f.flush()
            print(f"it {it + 1} | {wall_h:.3f} h | wm {row[3]:.4f} e8 {row[4]:.4f} | pi {row[5]:.3f} v {row[6]:.4f} imag_r {row[7]:.3f} surv {row[9]:.3f} "
                  f"| sim_r {row[10]:.3f} ep_len {row[11]:.1f} ep_ret {row[12]:.3f} term {term_frac:.2f} | {ips:.2f} it/s"
                  + (" | psi buf %d starts %.2f" % env.psi_stats() if args.psi > 0 else "")
                  + (" | skipped non-finite wm %d critic %d" % tuple(WM_SKIPS) if any(WM_SKIPS) else ""), flush=True)  # fmt: skip
            if args.dex_hands:  # grasp check-in from the current sim states (2026-11-16)
                gm = mdp.grasp_metrics(env.state(), env.f)
                gpath = os.path.join(args.log_dir, "grasp_log.csv")
                keys = ["n_hold", "thumb_cm", "tips_cm", "palm_cm", "wrap", "palm_only", "tilt_deg", "n_onset", "onset_palm_excess_cm"]
                new = not os.path.exists(gpath)
                with open(gpath, "a") as gf:
                    if new:
                        gf.write("iteration," + ",".join(keys) + "\n")
                    gf.write(f"{it + 1}," + ",".join(f"{gm.get(k, float('nan')):.4g}" for k in keys) + "\n")
                print(f"   grasp | hold hands {gm['n_hold']:.0f}: thumb {gm.get('thumb_cm', float('nan')):.1f} tips {gm.get('tips_cm', float('nan')):.1f} "
                      f"palm {gm.get('palm_cm', float('nan')):.1f} cm, wrap {gm.get('wrap', float('nan')):.2f} palm_only {gm.get('palm_only', float('nan')):.2f}, "
                      f"tilt {gm.get('tilt_deg', float('nan')):.0f} deg | onset palm excess {gm.get('onset_palm_excess_cm', float('nan')):.1f} cm", flush=True)
            stats = {k: [] for k in stats}
            agg = {k: [] for k in agg}
        if (it + 1) % args.ckpt_every == 0 or it + 1 == args.iterations:
            ck = {"wm": wm.state_dict(), "pi": pi.state_dict(), "critic": critic.state_dict(), "opt_wm": opt_wm.state_dict(),
                  "opt_pi": opt_pi.state_dict(), "opt_v": opt_v.state_dict(), "iteration": it + 1,
                  "wall_time": time.time() - t_start, "sim_steps": sim_steps, "args": vars(args),
                  "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}  # fmt: skip
            last = os.path.join(args.log_dir, "last.pt")
            torch.save(ck, last + ".tmp")
            os.replace(last + ".tmp", last)
            small = {k: ck[k] for k in ("pi", "wm", "iteration", "wall_time", "sim_steps", "args", "saved_at")}
            path = os.path.join(args.log_dir, f"ckpt_{it + 1:06d}.pt")
            torch.save(small, path + ".tmp")
            os.replace(path + ".tmp", path)
