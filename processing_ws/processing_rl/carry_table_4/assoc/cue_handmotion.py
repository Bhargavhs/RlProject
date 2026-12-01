"""Cue 4 (own-hand motion): rotation-invariant comparison of the wearer's own wrists seen by the ego camera with each body.

EgoHand gives the wearer's own wrists in the camera frame (hand_kp_cam joint 0, metres). Their DISTANCE from the camera,
|w_cam|, does not depend on the (unknown) head rotation, so it can be compared with |wrist_k - head_k| of each SMPL-X body
(left with left, right with right). Per take and hand the two series are demeaned (the camera sits a few cm off the head
joint) and compared; per (camera, body): Pearson correlation of the pooled demeaned series (cost = 1 - r) and the
median |difference| of the raw distances (reported only).
Frames: hand_conf > 0.5 and not flagged partner. L's left hand is unreliable (see SESSION_NOTES) -> only right is used for
cameras listed in cfg.get('handmotion_skip', {}).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import HEAD, ego_frame_map, load_cfg, load_take

WRIST = (20, 21)   # SMPL-X left, right wrist


def run(cfg):
    skip = cfg.get('handmotion_skip', {})
    cams = list(cfg['ego'])
    res = {}
    for cam in cams:
        ego_s, body_s, raw_e, raw_b = [], [], [], []
        for take in cfg['takes']:
            T = load_take(cfg, take)
            h = ego_frame_map(cfg, take, cam)
            idx = np.searchsorted(h['exo_frames'], T['exo'])
            ok = (idx < len(h['exo_frames']))
            idx = np.minimum(idx, len(h['exo_frames']) - 1)
            ok &= h['exo_frames'][idx] == T['exo']
            for side in (0, 1):
                if side in skip.get(cam, []): continue
                conf = h['hand_conf'][idx, side]; part = h['partner'][idx, side]
                w = np.linalg.norm(h['hand_kp_cam'][idx, side, 0], axis=-1)
                m = ok & (conf > 0.5) & ~part.astype(bool) & np.isfinite(w)
                if m.sum() < 20: continue
                bd = np.linalg.norm(T['J'][:, :, WRIST[side]] - T['J'][:, :, HEAD], axis=-1)   # (B, N)
                ego_s.append(w[m] - w[m].mean()); body_s.append(bd[:, m] - bd[:, m].mean(1, keepdims=True))
                raw_e.append(w[m]); raw_b.append(bd[:, m])
        E = np.concatenate(ego_s); Bd = np.concatenate(body_s, 1)
        r = np.array([np.corrcoef(E, Bd[b])[0, 1] for b in range(Bd.shape[0])])
        mad = np.median(np.abs(np.concatenate(raw_e)[None] - np.concatenate(raw_b, 1)), 1)
        res[cam] = dict(corr=r.round(3).tolist(), cost=(1 - r).round(3).tolist(), median_abs_diff_m=mad.round(3).tolist(),
                        n=int(len(E)))
    out = cfg['P'](cfg['out_dir']) / 'cache' / 'handmotion_cost.json'
    json.dump(res, open(out, 'w'), indent=1)
    for c in res: print(c, res[c])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cfg')
    run(load_cfg(ap.parse_args().cfg))
