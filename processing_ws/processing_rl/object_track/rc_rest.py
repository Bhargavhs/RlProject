"""Stage 1: robot resting pose (x, y, yaw; wheels on the floor) at the start and end of a take.
Seed = mean of both actors' palms during the first / last 'both hands low' segment. SAM2 image masks per cam,
box-prompted with the seed render; fit = occlusion-aware silhouette IoU (actor pixels not in the robot mask = unknown)
over a few frames, multi-start in yaw. Output <take>/rest.npz: T_start, T_end, iou_start/end, low_segs
Usage (cwd mamma): python rc_rest.py take_XX"""
import sys, os, numpy as np, cv2, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rc_common import *
from scipy.optimize import minimize
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

take = sys.argv[1]; out = f'{OUT}/{take}'; os.makedirs(out, exist_ok=True)
cams = load_calib(CALIB); J, dz, _ = load_take(take); P = palms(J); N = J.shape[1]
z = P[..., 2].min(1); low = (z < 0.30).all(0)
segs = []; s = None
for i, v in enumerate(low):
    if v and s is None: s = i
    if not v and s is not None: segs.append((s, i)); s = None
if s is not None: segs.append((s, N))
segs = [g for g in segs if g[1] - g[0] >= 5]
print(take, 'low segments', segs)
pred = SAM2ImagePredictor(build_sam2('configs/sam2.1/sam2.1_hiera_l.yaml', f'{M}/data/weights/sam2/sam2.1_hiera_large.pt', device='cuda'))
caps = {c: cv2.VideoCapture(f'{UND}/{take}/{c}.mp4') for c in CAMS}


def frame(c, f):
    caps[c].set(1, f); ok, im = caps[c].read(); assert ok; return im


SC = 0.5


def fit(frames, seed_xy, seed_yaw, tag):
    """SAM2 masks on `frames`, then rest-pose fit. Returns T, per-cam IoU, masks."""
    T0 = T_rest(seed_xy[0], seed_xy[1], seed_yaw)
    data = []
    for c in CAMS:
        for f in frames:
            im = frame(c, f); occ = actor_occ(take, c, f)
            # box prompt: union of the seed render over 4 yaws (yaw unknown), expanded
            u = np.concatenate([np.argwhere(render(cams[c], T_rest(seed_xy[0], seed_xy[1], seed_yaw + k * np.pi / 4))) for k in range(4)])
            if len(u) == 0: continue
            y0, x0 = u.min(0); y1, x1 = u.max(0)
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                pred.set_image(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
                ms, sc, _ = pred.predict(box=np.array([x0, y0, x1, y1], np.float32), multimask_output=True)
            # pick the mask with best score that is not mostly an actor
            best = None
            for m, s_ in zip(ms, sc):
                m = m > 0; a = m.sum()
                if a < 200: continue
                pen = (m & (occ > 0)).sum() / a
                v = s_ - pen
                if best is None or v > best[0]: best = (v, m)
            if best is None: continue
            m = best[1]
            occd = cv2.dilate(occ, np.ones((9, 9), np.uint8)) > 0
            small = lambda x: cv2.resize(x.astype(np.uint8), (int(IMG_W * SC), int(IMG_H * SC)), interpolation=cv2.INTER_NEAREST) > 0
            data.append((c, f, small(m), small(m | ~occd), best[0]))
    K = {c: dict(cams[c], K=np.diag([SC, SC, 1]) @ cams[c]['K']) for c in CAMS}

    def ious(T):
        res = {}
        for c, f, B, V, _ in data:
            r = render(K[c], T, (int(IMG_H * SC), int(IMG_W * SC)))
            i = (r & B).sum(); un = ((r & V) | B).sum(); res.setdefault(c, []).append(i / un if un else 0)
        return {c: float(np.mean(v)) for c, v in res.items()}

    def cost(p): return 1 - np.mean(list(ious(T_rest(p[0], p[1], p[2])).values()))
    best = None
    for k in range(8):
        r = minimize(cost, [seed_xy[0], seed_xy[1], seed_yaw + k * np.pi / 4], method='Nelder-Mead',
                     options=dict(xatol=1e-3, fatol=1e-4, maxiter=300, initial_simplex=None))
        if best is None or r.fun < best.fun: best = r
    T = T_rest(*best.x); io = ious(T)
    print(f'{tag}: xy {best.x[:2].round(3)} yaw {np.degrees(best.x[2]) % 360:.1f} IoU {io}', flush=True)
    return T, io, data


g0, g1 = segs[0], segs[-1]
def seed(g):
    m = (g[0] + g[1]) // 2; S = P[:, :, m].reshape(-1, 3).mean(0)
    a = P[0, :, m].mean(0) - P[1, :, m].mean(0); return S[:2], np.arctan2(a[1], a[0])
xy, yaw = seed(g0); fs = sorted({0, max(0, g0[0] - 10), max(0, g0[0] - 3)})
Ts, ios, ds = fit(fs, xy, yaw, 'start')
xy, yaw = seed(g1); fe = sorted({N - 1, min(N - 1, g1[1] + 3), min(N - 1, g1[1] + 10)})
Te, ioe, de = fit(fe, xy, yaw, 'end')
np.savez(f'{out}/rest.npz', T_start=Ts, T_end=Te, iou_start=list(ios.values()), iou_end=list(ioe.values()),
         low_segs=np.array(segs), start_frames=fs, end_frames=fe, floor_shift=dz)
# overlay for checking
S = '/tmp/claude-1005/-home-bhargav-MS-RlProject/c3c4bd46-6e4f-49d9-9ff4-2b31776c2b96/scratchpad/robot/'
rows = []
for T, f in ((Ts, fs[0]), (Te, fe[-1])):
    ims = []
    for c in CAMS:
        im = frame(c, f); m = render(cams[c], T)
        cnt, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(im, cnt, -1, (0, 255, 0), 2)
        ys, xs = np.nonzero(m); cy, cx = int(ys.mean()), int(xs.mean())
        y0, x0 = max(0, cy - 200), max(0, cx - 200); ims.append(cv2.resize(im[y0:y0 + 400, x0:x0 + 400], (400, 400)))
    rows.append(np.hstack(ims))
cv2.imwrite(f'{S}{take}_rest.jpg', np.vstack(rows))
