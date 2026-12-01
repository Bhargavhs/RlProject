"""Ad-hoc: trust cam2/cam3 mocap extrinsics, triangulate static points, PnP the remaining camera.
Usage: python pnp_cam1.py <take> [target_cam]  (anchors = the other two cams)."""
import sys, numpy as np, cv2
take = sys.argv[1] if len(sys.argv) > 1 else '1'; tgt = int(sys.argv[2]) if len(sys.argv) > 2 else 1
sys.argv = [sys.argv[0], take]
exec(open('search_conventions.py').read().split('N = int(')[0])
a, b = [c for c in (1, 2, 3) if c != tgt]
T = {c: Tm[c] @ Ems[c] for c in (1, 2, 3)}
def P(c): return K[c] @ np.linalg.inv(T[c])[:3]
N = int(cv2.VideoCapture(f'{DATA}/{take}/cam_1.mp4').get(7)); idx = np.linspace(0, N - 1, 12).astype(int)
fr = {c: frames(c, idx) for c in (1, 2, 3)}
for c in fr: fr[c].append(np.median(np.stack(fr[c]), 0).astype(np.uint8))
sift = cv2.SIFT_create(10000); bf = cv2.BFMatcher()
X3, D3, Dt, Ut = [], [], [], []
Ra, Rb = T[a][:3, :3], T[b][:3, :3]
Rab = Rb.T @ Ra; tab = Rb.T @ (T[a][:3, 3] - T[b][:3, 3])
Fab = np.linalg.inv(K[b]).T @ skew(tab) @ Rab @ np.linalg.inv(K[a])
nkept = 0
for k in range(len(fr[a])):
    g = {c: cv2.cvtColor(fr[c][k], cv2.COLOR_BGR2GRAY) for c in (a, b, tgt)}
    kp, ds = {}, {}
    for c in g: kp[c], ds[c] = sift.detectAndCompute(g[c], None)
    m = [x[0] for x in bf.knnMatch(ds[a], ds[b], k=2) if len(x) == 2 and x[0].distance < 0.9 * x[1].distance]
    pa = np.float32([kp[a][x.queryIdx].pt for x in m]); pb = np.float32([kp[b][x.trainIdx].pt for x in m])
    ok = sampson(Fab, pa, pb) < 1.5
    X = cv2.triangulatePoints(P(a), P(b), pa[ok].T, pb[ok].T); X = (X[:3] / X[3]).T
    # cheirality + reprojection + plausible room bounds
    keep = np.ones(len(X), bool)
    for c, p in ((a, pa[ok]), (b, pb[ok])):
        Xc = (X - T[c][:3, 3]) @ T[c][:3, :3]; u = Xc @ K[c].T; u = u[:, :2] / u[:, 2:]
        keep &= (Xc[:, 2] > 0.3) & (np.linalg.norm(u - p, axis=1) < 2)
    keep &= (np.abs(X) < 15).all(1)
    sel = np.array([x.queryIdx for x in m])[ok][keep]
    X3.append(X[keep]); D3.append(ds[a][sel]); nkept += keep.sum()
    Dt.append(ds[tgt]); Ut.append(np.float32([p.pt for p in kp[tgt]]))
print(f'triangulated {nkept} static points from cam{a}+cam{b}')
X3 = np.vstack(X3); D3 = np.vstack(D3)
obj, img = [], []
for k in range(len(Dt)):
    m = [x[0] for x in bf.knnMatch(Dt[k], D3, k=2) if len(x) == 2 and x[0].distance < 0.8 * x[1].distance]
    img.append(Ut[k][[x.queryIdx for x in m]]); obj.append(X3[[x.trainIdx for x in m]])
obj = np.vstack(obj).astype(np.float64); img = np.vstack(img).astype(np.float64)
print(f'{len(obj)} 2D-3D correspondences for cam{tgt}')
best = None
for it in range(5):
    ok, rv, tv, inl = cv2.solvePnPRansac(obj, img, K[tgt], None, iterationsCount=20000, reprojectionError=4.0, confidence=0.9999, flags=cv2.SOLVEPNP_SQPNP)
    if ok and (best is None or len(inl) > len(best[2])): best = (rv, tv, inl)
rv, tv, inl = best
rv, tv = cv2.solvePnPRefineLM(obj[inl[:, 0]], img[inl[:, 0]], K[tgt], None, rv, tv)
R_cw = cv2.Rodrigues(rv)[0]; R_wc = R_cw.T; t_wc = -R_wc @ tv.ravel()
print(f'PnP inliers: {len(inl)}/{len(obj)}')
for rb in (1, 2, 3):
    Tm_c = Tm[rb] @ Ems[rb]
    corr = Tm_c[:3, :3].T @ R_wc
    print(f'  vs rigid body ego_exo_cam{rb}: pos err {np.linalg.norm(t_wc - Tm_c[:3,3])*100:6.1f} cm, '
          f'rot err {np.degrees(np.linalg.norm(Rot.from_matrix(corr).as_rotvec())):6.1f} deg, '
          f'right-corr rotvec deg {np.degrees(Rot.from_matrix(corr).as_rotvec()).round(2)}')
print('PnP cam position', t_wc.round(3), ' optical axis', R_wc[:, 2].round(3))
np.savez(f'pnp_cam{tgt}_take{take}.npz', R_wc=R_wc, t_wc=t_wc, n_inl=len(inl))
