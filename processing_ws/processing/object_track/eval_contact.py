"""Ad-hoc: hand-to-box signed distance per actor per frame (SMPL-X from MaMMA ma_3d).
Palm point = mean of wrist + MCP joints of each hand (SMPL-X joint layout). Negative = inside box.
Usage: python eval_contact.py <box_traj npz> <ma_3d take dir>"""
import sys, glob, numpy as np
tr, d3 = sys.argv[1:3]; d = np.load(tr); T = d['T_world_obj']; half = np.array(d['dims']) / 2; rest = d['rest'] if 'rest' in d else None
# SMPL-X joints: 20 L wrist, 21 R wrist; left hand 25-39, right hand 40-54 (index1=25/40, middle1=28/43, pinky1=31/46, ring1=34/49, thumb1=37/52)
PALM = {'L': [20, 25, 28, 31, 34], 'R': [21, 40, 43, 46, 49]}
def sdist(p, T):
    q = (p - T[:3, 3]) @ T[:3, :3]; dq = np.abs(q) - half
    return np.linalg.norm(np.maximum(dq, 0)) + min(dq.max(), 0)
for b in sorted(glob.glob(f'{d3}/verts_joints_body_id-*.npz')):
    J = np.load(b)['pred_joints']; n = min(len(J), len(T)); carry = ~rest[:n] if rest is not None else np.ones(n, bool)
    for h, idx in PALM.items():
        s = np.array([sdist(J[f, idx].mean(0), T[f]) for f in range(n)])
        sc = s[carry]
        print(f'{b.split("-")[-1][:-4]} {h}: carry frames {carry.sum()}: dist median {np.median(sc)*100:+.1f} cm, '
              f'p10/p90 {np.percentile(sc,10)*100:+.1f}/{np.percentile(sc,90)*100:+.1f} cm, frames <3cm {np.mean(np.abs(sc)<0.03)*100:.0f}%, '
              f'penetrating >2cm {np.mean(sc<-0.02)*100:.0f}%')
