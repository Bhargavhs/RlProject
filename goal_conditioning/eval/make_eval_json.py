"""Collect every goal-conditioned handover test into one JSON (2026-12-10).
Source: the per-pair summaries that eval/success_eval.py printed (results/eval52_rescored.txt, eval_s3_62000_far.txt,
eval_mt_60000.txt) and the jitter lines of eval52_setdown.txt. The per-rollout JSON files those runs wrote are no longer
on disk, so per-pair values are the printed ones (success / survival over 6 rollouts, median distance over survived ones).
  python eval/make_eval_json.py results/eval_all.json"""
import json, re, sys, os
from collections import OrderedDict
HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
PAIR = re.compile(r"^(take_\d+)_(g\d+)\s+goal moved\s+([\d.]+) cm \| success\s+([\d.]+)% \| survived\s+([\d.]+)% \| "
                  r"median to goal\s+([\d.]+|nan) cm \| early ends at \[([^\]]*)\]")
JIT = re.compile(r"^(take_\d+_g\d+) (a\d) (\S+)\s*: legs mean\s+([\d.]+) p99\s+([\d.]+) flips\s+([\d.]+)% \| waist mean\s+([\d.]+) p99\s+([\d.]+) "
                 r"flips\s+([\d.]+)% \| arms mean\s+([\d.]+) p99\s+([\d.]+) flips\s+([\d.]+)%")

def sections(path):
    """{section title: [lines]} ("" for a file without == headers)."""
    out, cur = OrderedDict(), ""
    for line in open(os.path.join(HERE, path)):
        line = line.rstrip("\n")
        if line.startswith("== "):
            cur = line[3:].strip(); out[cur] = []
        else:
            out.setdefault(cur, []).append(line)
    return out

def pairs(lines):
    rows = []
    for l in lines:
        m = PAIR.match(l)
        if not m: continue
        take, g, off, ok, sv, med, early = m.groups()
        n_early = len([x for x in early.split(",") if x.strip()])
        rows.append({"take": take, "pair": g, "goal_offset_cm": float(off), "rollouts": 6, "success_rate": round(float(ok) / 100, 4),
                     "successes": round(float(ok) / 100 * 6), "survival_rate": round(float(sv) / 100, 4), "early_ends": n_early,
                     "median_bottle_to_goal_cm": None if med == "nan" else float(med)})
    return rows

def summary(rows):
    n = len(rows); s = sum(r["successes"] for r in rows)
    meds = [r["median_bottle_to_goal_cm"] for r in rows if r["median_bottle_to_goal_cm"] is not None]
    return {"pairs": n, "rollouts": 6 * n, "successes": s, "success_rate": round(s / (6 * n), 4),
            "survival_rate": round(sum(r["survival_rate"] for r in rows) / n, 4),
            "median_bottle_to_goal_cm_range": [min(meds), max(meds)] if meds else None,
            "pairs_never_succeeding": [f'{r["take"]}_{r["pair"]}' for r in rows if r["successes"] == 0]}

def test(name, run, ckpt, ref_dir, desc, rows, by_take=False):
    t = {"name": name, "run": run, "checkpoint_iteration": ckpt, "checkpoint": f"logs/{run}/ckpt_{ckpt:06d}.pt", "ref_dir": ref_dir,
         "description": desc, "summary": summary(rows)}
    if by_take:
        t["per_take"] = {k: summary([r for r in rows if r["take"] == k]) for k in sorted({r["take"] for r in rows})}
    t["pairs"] = rows
    return t

r52 = sections("eval52_rescored.txt"); s3 = sections("eval_s3_62000_far.txt"); mt = sections("eval_mt_60000.txt")
tests = [
    test("take06_52k_heldout_10cm", "wm_insp_t06_setdown_v1", 52000, "data/handover_sd_t06_eval_s",
         "take_06 policy, 13 held-out start/goal pairs, goal moved up to 10 cm (inside the training range)", pairs(r52["held-out 13 pairs (10 cm)"])),
    test("take06_52k_far_12_15cm", "wm_insp_t06_setdown_v1", 52000, "data/handover_sd_t06_far_s",
         "same 52k policy, goals 12 / 15 cm away in 8 directions (never trained)", pairs(r52["12/15 cm"])),
    test("take06_62k_far_12_15cm", "wm_insp_t06_setdown_s3", 62000, "data/handover_sd_t06_far_s",
         "take_06 policy after training on goals up to 15 cm, same 16 far pairs", pairs(s3[""])),
    test("seven_takes_60k_heldout", "wm_insp_mt_setdown_v1", 60000, "data/handover_sd_mt_evalall",
         "one policy for takes 02 05 06 07 08 10 11, held-out pairs (8 per take, 13 for take_06)", pairs(mt[""]), by_take=True),
]
jit = []
for l in sections("eval52_setdown.txt").get("jitter (clean rollouts, 52k check-in)", []):
    m = JIT.match(l)
    if not m: continue
    g = m.groups(); part = lambda i: {"mean": float(g[i]), "p99": float(g[i + 1]), "sign_flips_pct": float(g[i + 2])}
    jit.append({"clip": g[0], "robot": g[1], "source": "reference" if g[2] == "reference" else "policy_52k",
                "legs": part(3), "waist": part(6), "arms": part(9)})
out = {
    "project": "Two-G1 bottle handover with goal-conditioned set-down (Inspire hands, scanned olive bottle)",
    "protocol": {"rollouts_per_pair": 6, "noise": "1 clean rollout + 5 with Gaussian action noise std 0.05 (seeds 1-5)",
                 "success": "survived to the end (no termination), bottle within 5 cm of the goal (xy) and within 20 deg of upright",
                 "median_bottle_to_goal_cm": "median over the survived rollouts of that pair",
                 "simulator": "Isaac Lab + Newton, evaluate_multi.py; scoring eval/success_eval.py"},
    "tests": tests,
    "jitter_52k": {"description": "joint acceleration statistics, clean rollouts vs the reference (eval/jitter.py)", "rows": jit},
    "source_files": ["results/eval52_rescored.txt", "results/eval_s3_62000_far.txt", "results/eval_mt_60000.txt", "results/eval52_setdown.txt"],
}
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "eval_all.json"), "w"), indent=1)
for t in tests:
    s = t["summary"]; print(f'{t["name"]:28s} {s["pairs"]:3d} pairs {s["rollouts"]:4d} runs  success {100 * s["success_rate"]:5.1f}%  never: {s["pairs_never_succeeding"]}')
