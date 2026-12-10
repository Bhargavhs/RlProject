"""Jitter measure: joint acceleration (second difference at 50 Hz, rad/s^2) per joint group, sim recording vs its reference,
plus the share of steps where the acceleration sign flips (a back-and-forth twitch). Robots a0 (giver) / a1 (receiver).
  python results/jitter.py <ref_dir> <take> <record_prefix> [...]"""
import sys, numpy as np
sys.path.insert(0, '/workspace/supermimic')
from supermimic.robot import G1_JOINT_NAMES
G = {'legs': [i for i, n in enumerate(G1_JOINT_NAMES) if any(k in n for k in ('hip', 'knee', 'ankle'))],
     'waist': [i for i, n in enumerate(G1_JOINT_NAMES) if 'waist' in n],
     'arms': [i for i, n in enumerate(G1_JOINT_NAMES) if any(k in n for k in ('shoulder', 'elbow', 'wrist'))]}
dt = 0.02
def stats(q):
  acc = np.diff(q, 2, axis=0) / dt**2
  flip = (np.sign(acc[1:]) != np.sign(acc[:-1])) & (np.abs(acc[1:]) > 20) & (np.abs(acc[:-1]) > 20)
  return {g: (np.abs(acc[:, ix]).mean(), np.percentile(np.abs(acc[:, ix]), 99), flip[:, ix].mean() * 100) for g, ix in G.items()}
ref_dir, take = sys.argv[1], sys.argv[2]
for a in (0, 1):
  r = np.load(f'{ref_dir}/a{a}/{take}.npz')['joint_pos']
  rs = stats(r)
  print(f'{take} a{a} reference : ' + ' | '.join(f'{g} mean {v[0]:6.1f} p99 {v[1]:6.1f} flips {v[2]:4.1f}%' for g, v in rs.items()))
  for pre in sys.argv[3:]:
    s = np.load(f'{pre}_a{a}.npz'); al = s['alive'][:, 0].astype(bool); q = s['q'][al, 0, :29]
    ss = stats(q)
    print(f'{take} a{a} {pre.split("/")[-1][:22]:22s}: ' + ' | '.join(f'{g} mean {v[0]:6.1f} p99 {v[1]:6.1f} flips {v[2]:4.1f}%' for g, v in ss.items()))
