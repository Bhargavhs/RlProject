"""Success rates of goal-conditioned rollouts (evaluate_multi --record with many takes in one call; repeated with SM_EVAL_SEED).
Per clip and rollout: survived (no termination before the last 2 frames), final bottle position vs the goal (last planned
object frame), tilt. Success = survived, bottle within 5 cm of the goal and within 20 deg of upright.
  python results/success_eval.py <ref_dir> <record_prefix> [...]   -> per-clip table + overall; JSON to <first prefix>.success.json"""
import sys, json, numpy as np
ref = sys.argv[1]; pres = sys.argv[2:]; R = {}
for pre in pres:
  A = np.load(f'{pre}_a0.npz', allow_pickle=True); names = [str(n) for n in A['names']]
  for c, n in enumerate(names):
    r = np.load(f'{ref}/a0/{n}.npz'); T = len(r['box_pos_w'])
    al = A['alive'][:, c].astype(bool); k = np.flatnonzero(al)[-1]; f = int(A['f'][k, c])
    p = A['box_p'][k, c]; q = A['box_quat'][k, c]  # wxyz
    w, x, y, z = q; up = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)]); tilt = np.degrees(np.arccos(np.clip(up[2], -1, 1)))
    goal, demo = r['box_pos_w'][-1], r['box_pos_demo'][-1]
    surv = bool(al.sum() >= T - 3) and f >= T - 3; dg = float(np.linalg.norm((p - goal)[:2])) * 100
    R.setdefault(n, []).append(dict(survived=bool(surv), frame=f, T=T, to_goal=round(dg, 2), tilt=round(float(tilt), 1),
                                    goal_off=round(float(np.linalg.norm((goal - demo)[:2])) * 100, 1), ok=bool(surv and dg < 5 and tilt < 20)))
rows = []
for n, v in sorted(R.items()):
  ok = np.mean([x['ok'] for x in v]); sv = np.mean([x['survived'] for x in v]); dg = np.median([x['to_goal'] for x in v if x['survived']] or [np.nan])
  rows.append(ok); print(f'{n:22s} goal moved {v[0]["goal_off"]:5.1f} cm | success {ok*100:5.1f}% | survived {sv*100:5.1f}% | median to goal {dg:5.1f} cm | early ends at {[x["frame"] for x in v if not x["survived"]]}')
print(f'OVERALL {len(R)} clips x {len(pres)} rollouts: success {np.mean(rows)*100:.1f}%')
json.dump(R, open(pres[0] + '.success.json', 'w'), indent=1)
