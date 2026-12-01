"""Ad-hoc check of mocap+eye-hand extrinsics for 26-7-8 using feature matching.

For each camera pair: match ORB / SIFT features on static frames, estimate the
relative pose from the essential matrix (known K), and compare it to the relative
pose implied by each candidate extrinsics YAML. Also reports the Sampson
epipolar error of the RANSAC inliers under each candidate's F (a direct test of
the extrinsics) and projects every camera center into the other views.
Convention in YAML: T_world_camera (camera->world), quaternion order checked below.
"""
import os as _rlp_os  # portable paths: see paths.env.example
_RLP_SSD = _rlp_os.environ.get('RLP_SSD', '/media/bhargav/Extreme SSD')
import sys, itertools, yaml, cv2, numpy as np
from scipy.spatial.transform import Rotation as Rot

DATA = f'{_RLP_SSD}/sensor-data-undistorted/26-7-8'
CANDS = {'raw': 'mocap_eyehand_cam123_extrinsics.yml',
         'rotfix': 'mocap_eyehand_cam123_cam1rotfix1_extrinsics.yml'}
OUT = sys.argv[2] if len(sys.argv) > 2 else '.'
take = sys.argv[1] if len(sys.argv) > 1 else '1'

def load(path, qorder):
    cams = yaml.safe_load(open(f'{DATA}/{path}'))['cameras']; out = {}
    for k, c in cams.items():
        fx, fy, cx, cy = c['intrinsics']
        q = np.array(c['rotation_quaternion'])
        R = Rot.from_quat(q if qorder == 'xyzw' else q[[1, 2, 3, 0]]).as_matrix()
        out[int(k[-1])] = dict(K=np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]), R_wc=R, t_wc=np.array(c['translation']))
    return out

def frames(c, n=25):
    cap = cv2.VideoCapture(f'{DATA}/{take}/cam_{c}.mp4'); N = int(cap.get(7)); fr = []
    for i in np.linspace(0, N - 1, n).astype(int):
        cap.set(1, i); ok, f = cap.read()
        if ok: fr.append(f)
    return fr

def match(a, b, kind):
    ga, gb = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (a, b))
    if kind == 'orb':
        det = cv2.ORB_create(8000); norm = cv2.NORM_HAMMING
    else:
        det = cv2.SIFT_create(8000); norm = cv2.NORM_L2
    ka, da = det.detectAndCompute(ga, None); kb, db = det.detectAndCompute(gb, None)
    m = cv2.BFMatcher(norm).knnMatch(da, db, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.8 * x[1].distance]
    return (np.float32([ka[g.queryIdx].pt for g in good]), np.float32([kb[g.trainIdx].pt for g in good]))

def rel(ci, cj):  # pose of cam j in cam i frame: x_i = R x_j + t
    R = ci['R_wc'].T @ cj['R_wc']; t = ci['R_wc'].T @ (cj['t_wc'] - ci['t_wc']); return R, t

def skew(v): return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])

def sampson(F, p1, p2):
    x1 = np.c_[p1, np.ones(len(p1))]; x2 = np.c_[p2, np.ones(len(p2))]
    Fx1 = x1 @ F.T; Ftx2 = x2 @ F; num = np.sum(x2 * Fx1, 1) ** 2
    return np.sqrt(num / (Fx1[:, 0]**2 + Fx1[:, 1]**2 + Ftx2[:, 0]**2 + Ftx2[:, 1]**2))

def angdeg(R): return np.degrees(np.linalg.norm(Rot.from_matrix(R).as_rotvec()))

fr = {c: frames(c) for c in (1, 2, 3)}
bg = {c: np.median(np.stack(fr[c]), 0).astype(np.uint8) for c in fr}
cands = {f'{n}/{q}': load(p, q) for n, p in CANDS.items() for q in ('xyzw', 'wxyz')}
K = cands['raw/xyzw']

for kind in ('orb', 'sift'):
    print(f'\n===== {kind.upper()} (take {take}) =====')
    for i, j in itertools.combinations((1, 2, 3), 2):
        # pool matches across background + a few raw frames for more texture
        P1, P2 = [], []
        for a, b in [(bg[i], bg[j])] + [(fr[i][k], fr[j][k]) for k in (0, 12, 24)]:
            p, q = match(a, b, kind); P1.append(p); P2.append(q)
        p1, p2 = np.vstack(P1), np.vstack(P2)
        Ki, Kj = K[i]['K'], K[j]['K']
        n1 = cv2.undistortPoints(p1[:, None], Ki, None)[:, 0]; n2 = cv2.undistortPoints(p2[:, None], Kj, None)[:, 0]
        E, msk = cv2.findEssentialMat(n1, n2, np.eye(3), cv2.RANSAC, 0.999, 1.5 / 535)
        nin, Re, te, msk2 = cv2.recoverPose(E, n1, n2, np.eye(3), mask=msk.copy())
        inl = msk.ravel().astype(bool)
        # recoverPose gives x2 = Re x1 + te  ->  pose of cam i in cam j frame
        print(f'cam{i}-cam{j}: {len(p1)} matches, {inl.sum()} E-inliers, {nin} cheirality-ok')
        for name, C in cands.items():
            Rm, tm = rel(C[j], C[i])  # x_j = Rm x_i + tm
            F = np.linalg.inv(Kj).T @ skew(tm) @ Rm @ np.linalg.inv(Ki)
            e = sampson(F, p1[inl], p2[inl])
            tang = np.degrees(np.arccos(np.clip(abs(te.ravel() @ tm / np.linalg.norm(tm)), -1, 1)))
            print(f'   {name:12s} dR={angdeg(Rm @ Re.T):6.2f}deg  dt_dir={tang:6.2f}deg  '
                  f'sampson med={np.median(e):7.2f}px  <3px={np.mean(e < 3)*100:5.1f}%')

# Camera-center projection overlay (raw xyzw vs rotfix xyzw)
for name in ('raw/xyzw', 'rotfix/xyzw'):
    C = cands[name]; tiles = []
    for i in (1, 2, 3):
        im = fr[i][0].copy()
        for j in (1, 2, 3):
            if j == i: continue
            Xc = C[i]['R_wc'].T @ (C[j]['t_wc'] - C[i]['t_wc'])
            if Xc[2] <= 0: print(f'{name}: cam{j} behind cam{i}'); continue
            u = C[i]['K'] @ Xc; u = (u[:2] / u[2]).astype(int)
            cv2.circle(im, tuple(u), 18, (0, 0, 255), 4); cv2.putText(im, f'cam{j}', (u[0] + 20, u[1]), 0, 1.5, (0, 0, 255), 3)
            print(f'{name}: cam{j} center -> cam{i} pixel {u}')
        cv2.putText(im, f'cam{i} [{name}]', (20, 50), 0, 1.5, (0, 255, 0), 3)
        tiles.append(cv2.resize(im, (640, 360)))
    cv2.imwrite(f'{OUT}/centers_{name.replace("/", "_")}_t{take}.png', np.hstack(tiles))
