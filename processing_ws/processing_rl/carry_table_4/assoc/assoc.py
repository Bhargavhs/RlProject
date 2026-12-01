"""Ego camera <-> 3D person association: run / collect the cues, build cost matrices, assign, give confidences.

  conda activate mamma
  python assoc.py session_carry_table_4.json [--takes take_29 ...] [--run geometry cover appearance handmotion]
  python evidence.py session_carry_table_4.json          # sheets for each camera (after assoc.py)

Cues (each standalone, see their module docstrings):
  geometry   (cue_geometry.py)   all cams; primary. Cost = mean frame cost (0 = all detected people explained).
  cover      (cue_cover.py)      only cams in cfg['cover_cams']; cost = median wrist-head distance (m) while covered.
  appearance (cue_appearance.py) all cams; cost = relative-colour distance (lab_z_dist). Weak here (see notes).
  handmotion (cue_handmotion.py) all cams; cost = 1 - corr(own-wrist distance from camera, body wrist-head distance).
Per cue: Hungarian assignment over all cams that have a row (cover: only C/H -> partial assignment), margin to the
best assignment that differs, and (geometry) a block bootstrap over frames: support = fraction of resamples (2 s
blocks within each take) whose Hungarian assignment equals the reported one, per camera and jointly.
Final = geometry assignment; every other cue is reported as agree / disagree per camera.
Writes <out_dir>/assignment.json.
"""
import argparse
import json
import subprocess
import sys
from itertools import permutations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_cfg

HERE = Path(__file__).resolve().parent


def hungarian_full(C, rows):
    """C (n_rows x B), NaN = unknown. Returns best assignment dict row->body, cost, second-best (differing) cost."""
    nr, B = C.shape
    best = []
    for p in permutations(range(B), nr):
        v = C[np.arange(nr), list(p)]
        if np.isnan(v).any(): continue
        best.append((float(v.sum()), p))
    best.sort()
    a = {rows[i]: int(best[0][1][i]) for i in range(nr)}
    per_cam_margin = {}
    for i, r in enumerate(rows):   # best assignment in which this camera gets a different body
        alt = next(c for c, p in best if p[i] != best[0][1][i])
        per_cam_margin[r] = alt - best[0][0]
    return dict(assignment={r: f'body_{b}' for r, b in a.items()}, assignment_idx=a, assignment_cost=best[0][0],
                second_cost=best[1][0] if len(best) > 1 else None,
                margin=(best[1][0] - best[0][0]) if len(best) > 1 else None,
                runner_up={rows[i]: f'body_{best[1][1][i]}' for i in range(nr)} if len(best) > 1 else None,
                per_cam_margin=per_cam_margin)


def geometry(cfg, takes, n_boot, rng):
    d = np.load(cfg['P'](cfg['out_dir']) / 'cache' / 'geometry_frames.npz')
    sel = np.isin(d['take'], takes)
    cams = list(cfg['ego'])
    cost, cam, take, t = d['cost'][sel], d['cam'][sel], d['take'][sel], d['t'][sel]   # cost (F, B, O)
    B, O = cost.shape[1:]
    # offset per (cam, hyp): minimise the session mean (each hypothesis gets the same freedom)
    off = np.zeros((len(cams), B), int)
    for i, c in enumerate(cams):
        off[i] = cost[cam == c].mean(0).argmin(1)
    fc = np.stack([cost[f, np.arange(B), off[cams.index(cam[f])]] for f in range(len(cost))])      # (F, B)

    def matrix(mask):
        return np.array([fc[mask & (cam == c)].mean(0) if (mask & (cam == c)).any() else np.full(B, np.nan) for c in cams])
    out = dict(offsets_fwd_left_up_m={c: {f'body_{b}': d['offsets'][off[i, b]].tolist() for b in range(B)}
                                      for i, c in enumerate(cams)},
               tau_deg=float(d['tau_deg']), n_frames={c: int((cam == c).sum()) for c in cams})
    M = matrix(np.ones(len(fc), bool))
    out['session'] = dict(cost=M.round(4).tolist(), **hungarian_full(M, cams))
    # per-frame win counts (which hypothesis explains the frame best)
    out['frame_wins'] = {c: np.bincount(fc[cam == c].argmin(1), minlength=B).tolist() for c in cams}
    out['per_take'] = {}
    for tk in takes:
        Mt = matrix(take == tk)
        out['per_take'][tk] = dict(cost=Mt.round(4).tolist(), **{k: v for k, v in hungarian_full(Mt, cams).items()
                                                                if k in ('assignment', 'margin', 'per_cam_margin')})
    # block bootstrap (2 s blocks = ~8 samples at 4 Hz) within each take, all cams share the block draw
    blocks = []
    for tk in takes:
        ts = np.unique(t[take == tk])
        for s in range(0, len(ts), 8):
            blocks.append((tk, set(ts[s:s + 8].tolist())))
    best = out['session']['assignment_idx']
    hits = {c: 0 for c in cams}; joint = 0
    for _ in range(n_boot):
        pick = rng.integers(0, len(blocks), len(blocks))
        w = np.zeros(len(fc))
        for p in pick:
            tk, ts = blocks[p]
            w += (take == tk) & np.isin(t, list(ts))
        Mb = np.array([(fc[cam == c] * w[cam == c, None]).sum(0) / max(w[cam == c].sum(), 1e-9) for c in cams])
        a = hungarian_full(Mb, cams)['assignment_idx']
        for c in cams: hits[c] += a[c] == best[c]
        joint += all(a[c] == best[c] for c in cams)
    out['bootstrap'] = dict(n=n_boot, block='2 s within take', per_cam_support={c: hits[c] / n_boot for c in cams},
                            joint_support=joint / n_boot)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cfg')
    ap.add_argument('--takes', nargs='*')
    ap.add_argument('--run', nargs='*', default=[], help='cues to (re)compute first: geometry cover appearance handmotion')
    ap.add_argument('--boot', type=int, default=1000)
    a = ap.parse_args()
    cfg = load_cfg(a.cfg)
    takes = a.takes or cfg['takes']
    outd = cfg['P'](cfg['out_dir']); (outd / 'cache').mkdir(parents=True, exist_ok=True)
    lock = cfg.get('heavy_lock')
    for cue in a.run:   # heavy steps under the shared lock
        cmd = [sys.executable, str(HERE / f'cue_{cue}.py'), a.cfg] + (['--takes', *takes] if cue == 'geometry' else [])
        if lock: cmd = ['flock', lock] + cmd
        subprocess.run(cmd, check=True)
    cams = list(cfg['ego'])
    rng = np.random.default_rng(0)
    res = dict(session=cfg['session'], takes=takes, cams=cams, bodies=None, cues={})
    G = geometry(cfg, takes, a.boot, rng)
    res['cues']['geometry'] = G
    B = len(G['session']['cost'][0]); res['bodies'] = [f'body_{b}' for b in range(B)]

    cc = outd / 'cache' / 'cover_cost.json'
    if cc.exists():
        cv = json.load(open(cc))
        rows = [c for c in cams if c in cv]
        M = np.array([cv[c]['cost'] for c in rows], float)
        res['cues']['cover'] = dict(rows=rows, cost_median_wrist_head_m=M.round(3).tolist(),
                                    frac_hand_at_head={c: cv[c]['frac_hand_at_head'] for c in rows},
                                    n_frames={c: cv[c]['n_frames'] for c in rows},
                                    per_window_median_m={c: cv[c]['per_window_median_m'] for c in rows},
                                    **hungarian_full(np.nan_to_num(M, nan=9.0), rows))
    ac = outd / 'cache' / 'appearance_cost.json'
    if ac.exists():
        ap_ = json.load(open(ac))
        for key in ('lab_z_dist', 'clip_1mcos', 'hist_hellinger'):
            if key in ap_:
                M = np.array(ap_[key])
                res['cues'][f'appearance_{key}'] = dict(cost=M.round(4).tolist(), **hungarian_full(M, cams))
    hc = outd / 'cache' / 'handmotion_cost.json'
    if hc.exists():
        hm = json.load(open(hc))
        M = np.array([hm[c]['cost'] for c in cams])
        res['cues']['handmotion'] = dict(cost=M.round(4).tolist(), corr={c: hm[c]['corr'] for c in cams},
                                         **hungarian_full(M, cams))
    final = G['session']['assignment']
    res['assignment'] = {f'EgoCam_{c}': final[c] for c in cams}
    res['confidence'] = {f'EgoCam_{c}': dict(
        geometry_bootstrap_support=G['bootstrap']['per_cam_support'][c],
        geometry_margin_to_best_alternative=round(G['session']['per_cam_margin'][c], 4),
        takes_agreeing=sum(G['per_take'][tk]['assignment'][c] == final[c] for tk in takes),
        cues_agreeing=[k for k, v in res['cues'].items() if k != 'geometry' and c in v['assignment'] and
                       v['assignment'][c] == final[c]],
        cues_disagreeing={k: v['assignment'][c] for k, v in res['cues'].items() if k != 'geometry' and
                          c in v['assignment'] and v['assignment'][c] != final[c]}) for c in cams}
    res['joint_confidence'] = dict(geometry_bootstrap_joint_support=G['bootstrap']['joint_support'],
                                   geometry_margin=G['session']['margin'], runner_up=G['session']['runner_up'])
    for v in res['cues'].values():
        v.pop('assignment_idx', None)
        if 'session' in v: v['session'].pop('assignment_idx', None)
    json.dump(res, open(outd / 'assignment.json', 'w'), indent=1, default=float)
    print(json.dumps(dict(assignment=res['assignment'], confidence=res['confidence'],
                          joint=res['joint_confidence']), indent=1, default=float))


if __name__ == '__main__':
    main()
