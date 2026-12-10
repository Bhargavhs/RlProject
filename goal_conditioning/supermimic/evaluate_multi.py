"""Evaluate N-agent carry checkpoints (train_multi.py): one deterministic episode per take from its first frame,
no randomization. Reports the normalized return, failures (termination of any active robot or box > 0.3 m off),
box tracking error, and carry success (no termination, box within 10 cm of its reference at the end).

  python supermimic/evaluate_multi.py --run_dir logs/multi_take01 --watch
  python supermimic/evaluate_multi.py --run_dir logs/multi_take01 --ckpt logs/multi_take01/ckpt_012000.pt --record traj
      (writes traj_a0.npz ... traj_a{N-1}.npz for tools/render_carry.py --sim)

Runs trained with --task evaluate every take of every task (one env per take, keyed ``task/take``; takes with
different objects share the eval sim). --object_desc is taken from the run's args.
"""

import argparse
import glob
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--run_dir", type=str, required=True)
parser.add_argument("--watch", action="store_true")
parser.add_argument("--ckpt", type=str, default=None)
parser.add_argument("--record", type=str, default=None, help="prefix for traj_a{k}.npz")
parser.add_argument("--ref_dir", type=str, default=None, help="evaluate on other takes than the run's")
parser.add_argument("--takes", nargs="*", default=None)
parser.add_argument("--task", action="append", default=None, metavar="DIR[:take1,take2,...]", help="evaluate on other tasks than the run's")
parser.add_argument("--n_max", type=int, default=0, help="agent slots (default: the run's); the networks are N-agnostic")
add_launcher_args(parser)
args = parser.parse_args()
run_args = json.load(open(os.path.join(args.run_dir, "args.json")))
from supermimic.multi_tasks import max_agents, parse_task

# tasks: --task, else --ref_dir (single task), else the run's --task list, else the run's ref_dir / takes
own_data = not (args.task or args.ref_dir)
task_specs = args.task or (None if args.ref_dir else run_args.get("task"))
tasks = [parse_task(t) for t in task_specs] if task_specs else None
ref_dir = args.ref_dir or run_args["ref_dir"]
takes = args.takes if args.takes is not None else (None if args.ref_dir else run_args.get("takes"))  # --ref_dir alone: all its takes
OD = bool(run_args.get("object_desc", False))
if not args.n_max:
    if tasks:
        n_take = max_agents(tasks)
    else:
        names = [os.path.splitext(os.path.basename(f))[0] for f in glob.glob(os.path.join(ref_dir, "a0", "*.npz"))]
        names = [n for n in names if not takes or n in takes]
        n_take = max(sum(1 for k in range(64) if os.path.exists(os.path.join(ref_dir, f"a{k}", n + ".npz"))) for n in names)
    args.n_max = max(run_args.get("n_max", 2), n_take) if own_data else n_take
os.environ["SM_AGENTS"] = str(args.n_max)
os.environ["SM_HAND"] = run_args.get("hand", "inspire")
os.environ["SM_DEX"] = "1" if run_args.get("dex_hands", False) else "0"

import numpy as np
import torch

import supermimic.networks as networks
from supermimic.kinematics import G1Kinematics
from supermimic.mdp import MAX_STEP_REWARD, MDP
from supermimic.multi import pad_goal_state, ACT_BIAS, BODY_RESID, FINGER_RESID, flatten_state, MultiMDP, MultiMotion, MultiPolicy, joint
from supermimic.multi_env import MultiTrackingSim, make_sim
from supermimic.robot import default_q_full
from supermimic.rotations import mat_to_quat

torch.backends.cuda.matmul.allow_tf32 = True
dev = "cuda:0"
NA = args.n_max
kin = G1Kinematics(dev)
mm = MultiMotion(ref_dir, kin, dev, takes, n_max=NA, tasks=tasks)
m = mm.m
mdp = MultiMDP(MDP(kin, m, torch.tensor(default_q_full(), device=dev)), mm, obj_desc=OD)
C = mm.n_clips


DUMP = os.environ.get("SM_EVAL_DUMP", "")
DUMP_D = {"s": [], "a": [], "xi": [], "f": [], "alive": []}


@torch.no_grad()
def evaluate(env, ck, record=None):
    a_ = ck["args"]
    term_why = {}
    K, Hh = a_["goal_frames"], a_["hist"]
    networks.AMP_DTYPE = torch.bfloat16 if a_.get("amp", "none") == "bf16" else None
    assert bool(a_.get("object_desc", False)) == OD, "checkpoint and run args.json disagree on --object_desc"
    pi = MultiPolicy(m.goal_frame_dim * K, hist=Hh, obj_desc=OD).to(dev)
    pi.load_state_dict(pad_goal_state(ck["pi"], pi, K, m.goal_frame_dim))
    pi.eval()
    ids = torch.arange(C, device=dev)
    env.done_eval[:] = False
    env.failed_eval[:] = False
    env.reset(ids, m.clip_start[:C].clone() + int(os.environ.get("SM_EVAL_START", "0")))  # SM_EVAL_START: start this many frames into each take (diagnosis, 2026-12-06)
    clip_end = m.clip_end[:C].clone()
    ret, steps = torch.zeros(C, device=dev), torch.zeros(C, device=dev)
    box_err = torch.zeros(C, device=dev)
    box_final = torch.full((C,), float("nan"), device=dev)
    EVAL_NOISE = float(os.environ.get("SM_EVAL_NOISE", "0"))
    EVAL_GEN = torch.Generator(device=env.device if hasattr(env, "device") else "cuda").manual_seed(int(os.environ.get("SM_EVAL_SEED", "0")))
    hist = None
    keys = ("root_p", "root_quat", "q", "box_p", "box_quat", "f", "alive")
    traj = [{k: [] for k in keys} for _ in range(NA)]
    while not bool(env.done_eval.all()):
        S = env.state()
        o = mdp.obs(S, env.a_prev, env.xi, env.f)
        hist = o.unsqueeze(1).repeat(1, Hh, 1) if hist is None else torch.cat((hist[:, 1:], o.unsqueeze(1)), 1)
        a = joint(pi(hist, mdp.goal(env.f, K)), NA)
        if EVAL_NOISE > 0:  # SM_EVAL_NOISE / SM_EVAL_SEED (2026-12-07): repeated rollouts of the deterministic policy under small
            a = a + EVAL_NOISE * torch.randn(a.shape, device=a.device, generator=EVAL_GEN)  # action noise (robustness, success rates)
        # SM_EVAL_ACT (diagnosis, 2026-12-06): "ref" = no policy, PD targets on the next reference frame (body) and the
        # reference finger closure; "fingers" = the policy's body actions, its finger outputs zeroed (reference closure)
        EVAL_ACT = os.environ.get("SM_EVAL_ACT", "")
        if EVAL_ACT:
            from supermimic.multi_env import XI_DIM
            NQ_ = a.shape[-1] // NA
            fn = torch.minimum(env.f + 1, clip_end - 1)
            qr = m.q[mm.fv(fn)]  # (C, NA, NUM_J)
            for i in range(NA):
                if EVAL_ACT == "ref" and BODY_RESID:
                    a[:, i * NQ_ : i * NQ_ + 29] = 0.0  # the bias is the reference
                elif EVAL_ACT == "ref":
                    xo = env.xi[:, i * XI_DIM + 1 : i * XI_DIM + 30]
                    a[:, i * NQ_ : i * NQ_ + 29] = (qr[:, i, :29] - env.default_q - xo) / env.alpha
                a[:, i * NQ_ + 29 : (i + 1) * NQ_] = 0.0
        if ACT_BIAS:
            a = a + mdp.finger_bias(env.f)
        alive = ~env.done_eval.clone()
        if DUMP:  # SM_EVAL_DUMP (2026-12-06): full states + absolute actions per step, for results/wm_reset_error.py
            DUMP_D["s"].append(flatten_state(S).cpu()), DUMP_D["a"].append(a.cpu()), DUMP_D["xi"].append(env.xi.cpu())
            DUMP_D["f"].append(env.f.cpu()), DUMP_D["alive"].append(alive.cpu())
        if record:
            for i in range(NA):
                t = traj[i]
                t["root_p"].append(S[0][:, i].cpu()), t["root_quat"].append(mat_to_quat(S[1][:, i]).cpu()), t["q"].append(S[4][:, i].cpu())
                t["box_p"].append(S[6].cpu()), t["box_quat"].append(mat_to_quat(S[7]).cpu()), t["f"].append(env.f.cpu()), t["alive"].append(alive.cpu())
        e = torch.linalg.vector_norm(S[6] - m.box_p[env.f], dim=-1)
        box_err += torch.where(alive, e, 0.0)
        last = alive & (env.f >= clip_end - 1)
        box_final = torch.where(last, e, box_final)
        out = env.step(a)
        newly = alive & out["term"]
        if newly.any() and hasattr(env, "term_reasons"):  # which check(s) ended these episodes, per agent slot, with values
            for i in newly.nonzero().flatten().tolist():
                why = [f"a{k}:{name}={float(x[i, k]):.3f}" for name, (v, x) in env.term_reasons.items() for k in range(v.shape[1]) if bool(v[i, k])]
                term_why[mm.names[i]] = {"ref_frame": int(env.term_frame[i]), "reasons": why}
        ret += torch.where(alive, out["r"], 0.0)
        steps += alive.float()
        env.f = torch.minimum(env.f, clip_end - 1)
    if DUMP:
        S_ = env.state()
        DUMP_D["s"].append(flatten_state(S_).cpu())  # state after the last action
        np.savez_compressed(DUMP, **{k: torch.stack(v).numpy() for k, v in DUMP_D.items()})
    norm = ret / ((m.clip_len[:C] - 1).float() * MAX_STEP_REWARD)
    ok = ~env.failed_eval & (box_final < 0.10)
    res = {"term_reasons": term_why, "norm_return": norm.mean().item(), "n_failed": int(env.failed_eval.sum()), "failed": [mm.names[i] for i in env.failed_eval.nonzero().flatten().tolist()],
           "carry_success": int(ok.sum()), "box_err_mean_m": (box_err / steps.clamp(min=1)).mean().item(),
           "box_final_err_m": [round(x, 4) for x in box_final.tolist()], "n_agents": mm.n_agents.tolist(),
           "per_take": {mm.names[i]: round(norm[i].item(), 4) for i in range(C)}}  # fmt: skip
    if record:
        for i in range(NA):
            active = (mm.n_agents > i).cpu().numpy()
            np.savez_compressed(f"{record}_a{i}.npz", names=np.array(mm.names), active=active, obj_id=mm.take_obj.cpu().numpy(),
                                obj_half_extents=np.array([o["half_extents"] for o in mm.objects]), obj_mass=np.array([o["mass"] for o in mm.objects]), obj_type=np.array([o["type"] for o in mm.objects]),
                                static_boxes=mm.take_static.cpu().numpy(),
                                **{k: torch.stack(v).numpy() for k, v in traj[i].items()})  # fmt: skip
    return res


sim_cfg = make_sim(dev, args, NA, mm.n_obj, mm.n_static, sum(len(o.get("parts", ())) for o in mm.objects))
with launch_simulation(sim_cfg, args):
    env = MultiTrackingSim(sim_cfg, C, mm, mdp, eval_mode=True)
    if os.environ.get("SM_EVAL_COLLIDERS"):  # (diagnosis, 2026-12-06) the simulator's actual static collision shapes -> npz, then exit
        import warp as wp
        model = env.sim.backend_manager.get_model()
        out = {}
        for k in ("shape_body", "shape_transform", "shape_scale", "shape_type", "shape_world", "shape_flags"):
            if hasattr(model, k) and getattr(model, k) is not None:
                out[k] = getattr(model, k).numpy()
        keys = getattr(model, "shape_key", None) or getattr(model, "shape_label", None)
        if keys is not None:
            out["shape_key"] = np.array([str(x) for x in keys])
        out["env_origins"] = env.scene.env_origins.cpu().numpy()
        np.savez(os.environ["SM_EVAL_COLLIDERS"], **out)
        print("wrote", os.environ["SM_EVAL_COLLIDERS"], {k: v.shape for k, v in out.items()})
        sys.exit(0)
    if args.ckpt:
        res = evaluate(env, torch.load(args.ckpt, map_location=dev), args.record)
        print(json.dumps(res, indent=1))
        sys.exit(0)
    out_csv = os.path.join(args.run_dir, "eval.csv")
    done = set()
    if os.path.exists(out_csv):
        done = {int(l.split(",")[0]) for l in open(out_csv).read().strip().splitlines()[1:]}
    else:
        open(out_csv, "w").write("iteration,train_wall_h,saved_at,eval_at,norm_return,n_failed,carry_success,box_err_mean_m,failed\n")
    while True:
        for c in sorted(glob.glob(os.path.join(args.run_dir, "ckpt_*.pt"))):
            it = int(os.path.basename(c)[5:11])
            if it in done:
                continue
            ck = torch.load(c, map_location=dev)
            res = evaluate(env, ck)
            open(out_csv, "a").write(f"{it},{ck['wall_time'] / 3600:.4f},{ck['saved_at']},{time.strftime('%Y-%m-%d %H:%M:%S')},{res['norm_return']:.4f},"
                                     f"{res['n_failed']},{res['carry_success']},{res['box_err_mean_m']:.4f},{'|'.join(res['failed'])}\n")  # fmt: skip
            json.dump(res, open(c.replace(".pt", "_eval.json"), "w"), indent=1)
            print(f"[eval] it {it}: norm return {res['norm_return']:.4f}, failed {res['n_failed']}/{C}, carry ok {res['carry_success']}/{C}", flush=True)
            done.add(it)
        if not args.watch:
            break
        time.sleep(30)
