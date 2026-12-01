"""Ad-hoc: where is the physical floor in the (Z-up) calib world? Triangulate F-consistent
SIFT matches between two cams over several frames; histogram z of points near the capture area."""
import os as _rlp_os  # portable paths: see paths.env.example
_RLP_ROOT = _rlp_os.environ.get('RLP_ROOT') or _rlp_os.path.normpath(_rlp_os.path.join(_rlp_os.path.dirname(_rlp_os.path.abspath(__file__)), '../../..'))
import sys, cv2, numpy as np, itertools
sys.path.insert(0, '../id_repair'); from repair_mask_ids import load_calib
M = f'{_RLP_ROOT}/mamma'
cams = load_calib(f'{M}/configs/examples/calib/multiagent_26_7_8.yaml')
take = sys.argv[1] if len(sys.argv) > 1 else '01'
def P(c): cam = cams[c]; return cam['K'] @ np.c_[cam['R'].T, -cam['R'].T @ cam['C']]
def skew(v): return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
sift = cv2.SIFT_create(15000); bf = cv2.BFMatcher(); pts = []
for a, b in [('cam_2', 'cam_3'), ('cam_1', 'cam_2'), ('cam_1', 'cam_3')]:
    A, B = cams[a], cams[b]; R = B['R'].T @ A['R']; t = B['R'].T @ (A['C'] - B['C'])
    F = np.linalg.inv(B['K']).T @ skew(t) @ R @ np.linalg.inv(A['K'])
    ca, cb = (cv2.VideoCapture(f'{M}/data/multiagent_26_7_8/take_{take}/videos/{c}.mp4') for c in (a, b))
    n = int(ca.get(7)); P3 = []
    for f in np.linspace(0, n - 1, 10).astype(int):
        ca.set(1, f); cb.set(1, f); ia, ib = ca.read()[1], cb.read()[1]
        ka, da = sift.detectAndCompute(cv2.cvtColor(ia, 6), None); kb, db = sift.detectAndCompute(cv2.cvtColor(ib, 6), None)
        m = [x[0] for x in bf.knnMatch(da, db, k=2) if len(x) == 2 and x[0].distance < 0.8 * x[1].distance]
        pa = np.float32([ka[x.queryIdx].pt for x in m]); pb = np.float32([kb[x.trainIdx].pt for x in m])
        x1 = np.c_[pa, np.ones(len(pa))]; x2 = np.c_[pb, np.ones(len(pb))]; Fx = x1 @ F.T; Ftx = x2 @ F
        e = np.abs(np.sum(x2 * Fx, 1)) / np.sqrt(Fx[:, 0]**2 + Fx[:, 1]**2 + Ftx[:, 0]**2 + Ftx[:, 1]**2)
        ok = e < 1.0; X = cv2.triangulatePoints(P(a), P(b), pa[ok].T, pb[ok].T); X = (X[:3] / X[3]).T
        good = np.ones(len(X), bool)
        for c, p in ((a, pa[ok]), (b, pb[ok])):
            cam = cams[c]; Xc = (X - cam['C']) @ cam['R']; u = Xc @ cam['K'].T; u = u[:, :2] / u[:, 2:]
            good &= (Xc[:, 2] > 0.5) & (np.linalg.norm(u - p, axis=1) < 1.5)
        P3.append(X[good])
    P3 = np.vstack(P3); near = P3[(np.abs(P3[:, 0]) < 3) & (np.abs(P3[:, 1]) < 3) & (P3[:, 2] < 0.6)]
    h, edges = np.histogram(near[:, 2], bins=np.arange(-0.6, 0.61, 0.05))
    print(f'{a}-{b}: {len(P3)} pts, {len(near)} low pts near area; z hist (5cm bins from -0.60):')
    print('   ', ' '.join(f'{e:+.2f}:{c}' for e, c in zip(edges[:-1], h) if c))
    pts.append(near)
