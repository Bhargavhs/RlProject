"""Stage 3: per-frame 6-DoF robot pose from the SAM2 masks (3 cams), occlusion-aware silhouette IoU of the union of
part convex hulls. Forward pass from the start rest pose, backward pass from the end rest pose, single switch frame
with the lowest total cost (as in processing/object_track/track_box.py). Candidates per frame: previous pose,
constant-velocity prediction, previous pose moved with the actors' mean palm, each refined by Nelder-Mead.
Output <take>/track_raw.npz: T_world_obj (N,4,4) in the calib world, iou (N,3), cost (N,), vis (N,3)
Usage: python rc_track.py take_XX"""
import sys, os, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rc_common import *
from scipy.optimize import minimize
take = sys.argv[1]; out = f'{OUT}/{take}'; R0 = np.load(f'{out}/rest.npz')
cams = load_calib(CALIB); J, dz, _ = load_take(take); P = palms(J); N = J.shape[1]
pc = P.reshape(4, N, 3).mean(0)                                    # mean of the 4 palms
SC = 0.5; MIN_PX = 120; LAM_ROT, LAM_T, LAM_FLOOR = 0.02, 2.0, 50.0

crop, B, V, w, K = {}, {}, {}, {}, {}
for c in CAMS:
    ms = [cv2.imread(f'{out}/sam2/{c}/{f:04d}.png', 0) > 0 for f in range(N)]
    allm = np.any(ms, 0); ys, xs = np.nonzero(allm)
    if len(ys) == 0: print(c, 'no SAM2 mask: cam unused'); continue
    x0, y0 = max(0, xs.min() - 60), max(0, ys.min() - 60); x1, y1 = min(IMG_W, xs.max() + 60), min(IMG_H, ys.max() + 60)
    crop[c] = (x0, y0); sh = (int((y1 - y0) * SC), int((x1 - x0) * SC))
    rs = lambda a: cv2.resize(a[y0:y1, x0:x1].astype(np.uint8), sh[::-1], interpolation=cv2.INTER_NEAREST) > 0
    B[c] = np.stack([rs(m) for m in ms])
    V[c] = np.stack([B[c][f] | ~rs(cv2.dilate(actor_occ(take, c, f), np.ones((9, 9), np.uint8))) for f in range(N)])
    w[c] = np.clip(B[c].reshape(N, -1).sum(1) / MIN_PX, 0, 1)
    Kc = cams[c]['K'].copy(); Kc[0, 2] -= x0; Kc[1, 2] -= y0; Kc[:2] *= SC; K[c] = dict(cams[c], K=Kc)
    print(c, 'crop', sh, 'mask px p50', np.median(B[c].reshape(N, -1).sum(1)), flush=True)

ALLV = np.concatenate(list(PARTS.values()))
USE = [c for c in CAMS if c in B]
from scipy.spatial import cKDTree
_V = []
for l in open(MESH):
    if l.startswith('v '): _V.append(list(map(float, l.split()[1:4])))
TREE = cKDTree(np.array(_V)[::4]); LAM_HAND, HAND_OK, HAND_ENGAGE = 40.0, 0.06, 0.10
PAL = P.reshape(4, N, 3)


def hand_term(f, T, engaged):
    if not engaged.any(): return 0.0
    loc = (PAL[engaged, f] - T[:3, 3]) @ T[:3, :3]; dd = TREE.query(loc)[0]
    return LAM_HAND * np.mean(np.maximum(0.0, dd - HAND_OK) ** 2)


def sil(f, T):
    io = []
    for c in USE:
        r = render(K[c], T, B[c].shape[1:]); b = B[c][f]; i = (r & b).sum(); u = ((r & V[c][f]) | b).sum()
        io.append(i / u if u else 0.0)
    io = np.array(io); wt = np.array([w[c][f] for c in USE])
    return (wt * (1 - io)).sum() / max(wt.sum(), 1e-6), io


def Tx(x, Rr): return make_T(Rot.from_rotvec(x[:3]).as_matrix() @ Rr, x[3:])
def geo(R1, R2): return np.linalg.norm(Rot.from_matrix(R1.T @ R2).as_rotvec())


def track(T0, order):
    Ts, cs, ios = {}, {}, {}; prev = prev2 = T0; fprev = order[0]
    for k, f in enumerate(order):
        dR = Rot.from_rotvec(0.5 * Rot.from_matrix(prev[:3, :3] @ prev2[:3, :3].T).as_rotvec()).as_matrix()
        pred = make_T(dR @ prev[:3, :3], prev[:3, 3] + 0.8 * (prev[:3, 3] - prev2[:3, 3]))
        hand = make_T(prev[:3, :3], prev[:3, 3] + (pc[f] - pc[fprev]))

        dprev = TREE.query((PAL[:, f] - prev[:3, 3]) @ prev[:3, :3])[0]; engaged = dprev < HAND_ENGAGE
        def cost(x, Rr):
            T = Tx(x, Rr); s, _ = sil(f, T); s = s + hand_term(f, T, engaged); X = ALLV @ T[:3, :3].T + T[:3, 3]
            return s + LAM_ROT * geo(T[:3, :3], prev[:3, :3]) ** 2 + LAM_T * min(np.sum((T[:3, 3] - pred[:3, 3]) ** 2), 0.01) \
                + LAM_FLOOR * max(0.0, -X[:, 2].min())
        best = None
        for C in (prev, pred, hand):
            r = minimize(cost, np.r_[np.zeros(3), C[:3, 3]], args=(C[:3, :3],), method='Nelder-Mead',
                         options=dict(xatol=1e-4, fatol=1e-5, maxiter=500))
            if best is None or r.fun < best[0]: best = (r.fun, Tx(r.x, C[:3, :3]))
        T = best[1]; Ts[f] = T; cs[f] = best[0]; ios[f] = np.array([sil(f, T)[1][USE.index(c)] if c in USE else np.nan for c in CAMS])
        prev2, prev, fprev = prev, T, f
        if k % 40 == 0: print(f'  f {f}: cost {best[0]:.3f} iou {ios[f].round(2)} z {T[2, 3]:.2f}', flush=True)
    return Ts, cs, ios


print('forward'); Tf, cf, iof = track(R0['T_start'], list(range(N)))
print('backward'); Tb, cb, iob = track(R0['T_end'], list(range(N - 1, -1, -1)))
cfa = np.array([cf[f] for f in range(N)]); cba = np.array([cb[f] for f in range(N)])
tot = np.array([cfa[:k].sum() + cba[k:].sum() for k in range(N + 1)]); k = int(np.argmin(tot))
T = np.stack([Tf[f] if f < k else Tb[f] for f in range(N)]); cost = np.where(np.arange(N) < k, cfa, cba)
iou = np.stack([iof[f] if f < k else iob[f] for f in range(N)])
jump = np.linalg.norm(Tf[k - 1][:3, 3] - Tb[k][:3, 3]) if 0 < k < N else 0
print(f'switch {k}: fwd {cfa.sum():.2f} bwd {cba.sum():.2f} comb {tot[k]:.2f}; fwd/bwd disagreement at switch {jump * 100:.1f} cm')
np.savez(f'{out}/track_raw.npz', T_world_obj=T, iou=iou, cost=cost, vis=np.stack([w[c] if c in w else np.zeros(N) for c in CAMS], 1), switch=k,
         T_fwd=np.stack([Tf[f] for f in range(N)]), T_bwd=np.stack([Tb[f] for f in range(N)]))
print(f'mean IoU/cam {np.nanmean(iou, 0).round(3)}, frames cost>0.35: {(cost > 0.35).sum()}, z range {T[:, 2, 3].min():.2f}..{T[:, 2, 3].max():.2f}')
