"""Ad-hoc: brute-force mocap->camera convention + cam/rigid-body assignment for 26-7-8.

T_world_cam = T_world_marker(csv, averaged) @ [T_marker_sensor or its inverse] @ C,
C in the 24 axis-aligned rotations. Score = fraction of SIFT/ORB ratio-test matches
(all pairs, several frames) with Sampson error < 3px under the implied F.
"""
import os as _rlp_os  # portable paths: see paths.env.example
_RLP_SSD = _rlp_os.environ.get('RLP_SSD', '/media/bhargav/Extreme SSD')
import itertools, sys, cv2, numpy as np, yaml
from scipy.spatial.transform import Rotation as Rot

ROOT = f'{_RLP_SSD}'
DATA = f'{ROOT}/sensor-data-undistorted/26-7-8'
take = sys.argv[1] if len(sys.argv) > 1 else '1'

def mocap_poses():
    rows = open(f'{ROOT}/mocap/26-7-8/ego-exo-cam-take.csv').read().splitlines()
    names = rows[3].split(','); data = np.array([[float(x) if x else np.nan for x in r.split(',')] for r in rows[7:] if r.strip()])
    out = {}
    for n in sorted(set(names[2:])):
        cols = [k for k, x in enumerate(names) if x == n]  # qx qy qz qw px py pz
        q = data[:, cols[:4]]; p = data[:, cols[4:7]]; ok = ~np.isnan(q).any(1)
        q = q[ok]; q *= np.sign(q @ q[0])[:, None]
        T = np.eye(4); T[:3, :3] = Rot.from_quat(q.mean(0)).as_matrix(); T[:3, 3] = p[ok].mean(0)
        out[int(n[-1])] = T
        print(f'{n}: {ok.sum()} frames, pos std {p[ok].std(0).max()*1000:.1f}mm')
    return out

def axis_rots():
    Rs = []
    for perm in itertools.permutations(range(3)):
        for s in itertools.product((1, -1), repeat=3):
            M = np.zeros((3, 3)); M[range(3), perm] = s
            if np.linalg.det(M) > 0: Rs.append(M)
    return Rs

def frames(c, idx):
    cap = cv2.VideoCapture(f'{DATA}/{take}/cam_{c}.mp4'); out = []
    for i in idx: cap.set(1, i); out.append(cap.read()[1])
    return out

def match(a, b):
    ga, gb = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (a, b))
    det = cv2.SIFT_create(8000)
    ka, da = det.detectAndCompute(ga, None); kb, db = det.detectAndCompute(gb, None)
    m = cv2.BFMatcher().knnMatch(da, db, k=2)
    g = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.85 * x[1].distance]
    return np.float32([ka[x.queryIdx].pt for x in g]), np.float32([kb[x.trainIdx].pt for x in g])

def skew(v): return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
def sampson(F, p1, p2):
    x1 = np.c_[p1, np.ones(len(p1))]; x2 = np.c_[p2, np.ones(len(p2))]
    a = x1 @ F.T; b = x2 @ F
    return np.sqrt(np.sum(x2 * a, 1) ** 2 / (a[:, 0]**2 + a[:, 1]**2 + b[:, 0]**2 + b[:, 1]**2))

Tm = mocap_poses()
Kd = {c: np.load(f'{ROOT}/cam{c}_fisheye_1280_720_6cm_improved.npz')['K'] for c in (1, 2, 3)}
Ky = {int(k[-1]): v['intrinsics'] for k, v in yaml.safe_load(open(f'{DATA}/mocap_eyehand_cam123_extrinsics.yml'))['cameras'].items()}
K = {c: np.array([[Ky[c][0], 0, Ky[c][2]], [0, Ky[c][1], Ky[c][3]], [0, 0, 1]]) for c in Ky}
Ems = {c: np.load(f'{ROOT}/cam{c}_eyehand.npz')['T_marker_sensor'] for c in (1, 2, 3)}

N = int(cv2.VideoCapture(f'{DATA}/{take}/cam_1.mp4').get(7)); idx = np.linspace(0, N - 1, 8).astype(int)
fr = {c: frames(c, idx) for c in (1, 2, 3)}
M = {}
for i, j in itertools.combinations((1, 2, 3), 2):
    P = [match(fr[i][k], fr[j][k]) for k in range(len(idx))]
    M[(i, j)] = (np.vstack([p for p, _ in P]), np.vstack([q for _, q in P]))
    print(f'pair {i}-{j}: {len(M[(i, j)][0])} putative matches')

def score(T):  # T: video cam -> T_world_cam
    res = {}
    for (i, j), (p1, p2) in M.items():
        R = T[j][:3, :3].T @ T[i][:3, :3]; t = T[j][:3, :3].T @ (T[i][:3, 3] - T[j][:3, 3])
        F = np.linalg.inv(K[j]).T @ skew(t) @ R @ np.linalg.inv(K[i])
        res[(i, j)] = np.mean(sampson(F, p1, p2) < 3)
    return res

results = []
for assign in itertools.permutations((1, 2, 3)):   # video cam_c uses rigid body assign[c-1]
    for inv in (False, True):
        for ci, C in enumerate(axis_rots()):
            Ce = np.eye(4); Ce[:3, :3] = C
            T = {c: Tm[rb] @ (np.linalg.inv(Ems[rb]) if inv else Ems[rb]) @ Ce for c, rb in zip((1, 2, 3), assign)}
            s = score(T); results.append((np.mean(list(s.values())), assign, inv, ci, s))
results.sort(key=lambda r: -r[0])
R24 = axis_rots()
for r in results[:12]:
    print(f'mean={r[0]*100:5.1f}%  assign(video1,2,3->rb)={r[1]} invEH={r[2]} C={R24[r[3]].astype(int).tolist()} ' +
          ' '.join(f'{k[0]}{k[1]}:{v*100:.1f}%' for k, v in r[4].items()))
print('K npz vs yml max diff:', max(np.abs(Kd[c] - K[c]).max() for c in K))
