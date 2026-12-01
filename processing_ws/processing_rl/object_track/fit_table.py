"""Static floor-resting pose of the pedestal table for one take (x, y, yaw on the floor + telescoping top offset dh).

Masks: SAM2 image predictor on K frames per cam. First pass (no pose yet): positive point on the table top just in
front of the bottle while the bottle rests on it (bottle_traj.npz), negatives on the actors and the bottle. Later
passes: box = rendered table bbox, positives = visible projected part centres, negatives = actors.
Fit: occlusion-aware silhouette IoU (actor + bottle pixels not in the table mask are unknown) over all frames/cams,
grid over yaw/xy, then Nelder-Mead on (x, y, yaw, dh). Two prompt/fit rounds.
Output <take>/table_pose.npz: T_world_obj (4,4) (object frame: table_common docstring), dh, iou (ncam,), iou_frames (K,ncam), frames
Reported IoU: plain (iou) and with a 2 px (half-res) tolerance (iou_tol2px).
Several takes (the table is static across hand_over_test: take_01 vs take_03 single fits agree within 1.4 cm / 0.7 deg)
are fitted jointly by pooling K frames per take; the same pose is written to every take and to session_table_pose.npz.
Usage: python fit_table.py take_XX [take_YY ...] [--init take_ZZ] [--K 6]   (cwd: mamma/segmentation)
"""
import sys, os, glob, argparse, cv2, numpy as np, torch
from scipy.optimize import minimize
from bt_common import *
from table_common import render, make_T, parts_posed, BIG_PARTS, DH_MAX
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

ap = argparse.ArgumentParser(); ap.add_argument('takes', nargs='+'); ap.add_argument('--init', default=None); ap.add_argument('--K', type=int, default=6)
a = ap.parse_args(); cams = load_calib(CALIB)
J, bc, base, frames = {}, {}, {}, []      # frames: list of (take, f)
S = 0.5; HS, WS_ = int(IMG_H * S), int(IMG_W * S)
pred = SAM2ImagePredictor(build_sam2('configs/sam2.1/sam2.1_hiera_l.yaml', f'{M}/data/weights/sam2/sam2.1_hiera_large.pt', device='cuda'))
BOTTLE_P = silhouette_points()

init_T, init_dh = None, None
if a.init:
    P0 = np.load(f'{OUT}/{a.init}/table_pose.npz'); init_T, init_dh = P0['T_world_obj'], float(P0['dh'])
for t in a.takes:
    J[t] = np.load(f'{EXPORT}/{t}.npz')['joints']; N = J[t].shape[1]
    B = np.load(f'{OUT}/{t}/bottle_traj.npz'); bc[t] = B['centre']; base[t] = B['centre'] - HALF_LEN * B['axis']
    on_table = B['rest'] & (base[t][:, 2] > 0.4)
    if init_T is None and on_table.any():
        fr = np.unique(np.where(on_table)[0][np.linspace(0, on_table.sum() - 1, a.K).round().astype(int)])
    elif init_T is None and t == a.takes[0]:
        sys.exit('first take has no bottle-on-table frames; pass --init <take with a table pose>')
    else: fr = np.linspace(0, N - 1, a.K).round().astype(int)
    frames += [(t, int(f)) for f in fr]
print('frames', frames)
ims = {}
for t in a.takes:
    for c in CAMS:
        cap = cv2.VideoCapture(f'{UND}/{t}/{c}.mp4'); want = {f for tt, f in frames if tt == t}; f = 0
        while want:
            ok, im = cap.read()
            if f in want: ims[(c, (t, f))] = im; want.discard(f)
            f += 1
occ = {}
for c in CAMS:
    for t, f in frames:
        o = np.zeros((IMG_H, IMG_W), np.uint8)
        for p in glob.glob(f'{ACTOR_MASKS}/{t}/{c}/masks/mask_{f:04d}_*.png'): o |= (cv2.imread(p, 0) > 0).astype(np.uint8)
        bm = f'{OUT}/{t}/sam2_masks/{c}/{f:04d}.png'
        if os.path.exists(bm): o |= (cv2.imread(bm, 0) > 0).astype(np.uint8)
        occ[(c, (t, f))] = cv2.resize(cv2.dilate(o, np.ones((9, 9), np.uint8)), (WS_, HS), interpolation=cv2.INTER_NEAREST) > 0


def actor_negatives(c, tf):
    t, f = tf; pts = []
    for k in range(J[t].shape[0]):
        for j in (0, 3, 6, 9, 12, 15, 16, 17, 18, 19, 20, 21):
            u, d = project(cams[c], J[t][k, f, j])
            if 0 <= u[0] < IMG_W and 0 <= u[1] < IMG_H: pts.append(u)
    u, _ = project(cams[c], bc[t][f])
    if 0 <= u[0] < IMG_W and 0 <= u[1] < IMG_H: pts.append(u)
    return pts


def get_masks(T=None, dh=None):
    masks = {}
    for c in CAMS:
        for f in frames:
            pred.set_image(cv2.cvtColor(ims[(c, f)], cv2.COLOR_BGR2RGB))
            neg = actor_negatives(c, f); box = None
            if T is None:   # point on the top, 6 cm in front of the bottle base (towards the camera)
                bs = base[f[0]][f[1]]; d = cams[c]['C'][:2] - bs[:2]; d /= np.linalg.norm(d)
                pos = [project(cams[c], np.r_[bs[:2] + 0.06 * d, bs[2] - 0.005])[0]]
            else:
                r = render(cams[c], T, dh, (IMG_H, IMG_W), 1.0); ys, xs = np.nonzero(r)
                if not len(xs): continue
                box = np.array([xs.min(), ys.min(), xs.max(), ys.max()], np.float32)
                full_occ = cv2.resize(occ[(c, f)].astype(np.uint8), (IMG_W, IMG_H), interpolation=cv2.INTER_NEAREST) > 0
                pos = []
                for k, X in parts_posed(T, dh).items():
                    if not any(k.startswith(p) for p in BIG_PARTS): continue
                    u, _ = project(cams[c], X.mean(0)); ui = u.astype(int)
                    if 0 <= ui[0] < IMG_W and 0 <= ui[1] < IMG_H and not full_occ[ui[1], ui[0]]: pos.append(u)
            if not pos: continue
            pc = np.array(pos + neg, np.float32); pl = np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(np.int32)
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                m, sc, _ = pred.predict(point_coords=pc, point_labels=pl, box=box, multimask_output=box is None)
            k = int(np.argmax(sc)) if box is None else 0
            masks[(c, f)] = cv2.resize(m[k].astype(np.uint8), (WS_, HS), interpolation=cv2.INTER_NEAREST) > 0
    return masks


DIL = [0]   # tolerance (px at working res): thin parts (columns ~5 px) make plain IoU brittle


def dil(m, k): return cv2.dilate(m.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0 if k else m


def ious(p, masks, k=None):
    k = DIL[0] if k is None else k
    T = make_T(p[0], p[1], p[2]); out = np.full((len(frames), len(CAMS)), np.nan)
    for j, c in enumerate(CAMS):
        r = dil(render(cams[c], T, p[3], (HS, WS_), S), k)
        for i, f in enumerate(frames):
            if (c, f) not in masks: continue
            b = dil(masks[(c, f)], k); v = b | ~occ[(c, f)]; u = ((r & v) | b).sum()
            out[i, j] = (r & b).sum() / u if u else 0
    return out


def cost(p, masks): return 1 - np.nanmean(ious(p, masks)) + 2.0 * max(0, abs(p[3]) - DH_MAX)


def fit(masks, p0=None):
    if p0 is None:
        top = np.mean([base[t][f] for t, f in frames], 0); dh0 = top[2] - TABLE_TOP_Z; best = None
        DIL[0] = 8
        for yaw in np.radians(np.arange(0, 180, 10)):
            for ox in np.array([-0.8, -0.5, -0.25, 0, 0.25, 0.5, 0.8]) * TABLE_HALF_XY[0]:
                for oy in np.array([-0.55, 0, 0.55]) * TABLE_HALF_XY[1]:
                    cx = top[0] - (np.cos(yaw) * ox - np.sin(yaw) * oy); cy = top[1] - (np.sin(yaw) * ox + np.cos(yaw) * oy)
                    p = np.array([cx, cy, yaw, dh0]); v = cost(p, masks)
                    if best is None or v < best[0]: best = (v, p)
        starts = [best[1]]
        print(f'grid best cost {best[0]:.3f} at {best[1].round(3)}')
    else: starts = [p0, p0 + [0, 0, np.pi, 0]]
    res = None
    for kd in (8, 4, 2):
      DIL[0] = kd; res = None
      for s in starts:
        r = minimize(cost, s, args=(masks,), method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-5, maxiter=600,
                     initial_simplex=np.vstack([s, s + np.diag([0.05, 0.05, 0.1, 0.03])])))
        if res is None or r.fun < res.fun: res = r
      starts = [res.x]
    return res.x, res.fun


p = None
if init_T is not None: p = np.array([init_T[0, 3], init_T[1, 3], np.arctan2(init_T[1, 0], init_T[0, 0]), init_dh])
masks = get_masks(None if p is None else make_T(*p[:3]), None if p is None else p[3])
for rnd in range(3):
    p, cst = fit(masks, p)
    io = ious(p, masks, 0)
    print(f'round {rnd}: pose x {p[0]:.3f} y {p[1]:.3f} yaw {np.degrees(p[2]) % 360:.1f} deg dh {p[3]:+.3f} m | cost {cst:.3f} IoU/cam {np.nanmean(io, 0).round(3)}', flush=True)
    if rnd < 2: masks = get_masks(make_T(*p[:3]), p[3])
T = make_T(*p[:3]); io = ious(p, masks, 0); io2 = ious(p, masks, 2)
AX = 'object frame = table.obj (Y-up) rotated +90 deg about x to Z-up: +x long side, +y depth, +z up, origin mesh origin (floor level)'
for t in a.takes:
    sel = [i for i, (tt, _) in enumerate(frames) if tt == t]
    np.savez(f'{OUT}/{t}/table_pose.npz', T_world_obj=T, dh=p[3], iou=np.nanmean(io[sel], 0), iou_tol2px=np.nanmean(io2[sel], 0),
             iou_frames=io[sel], frames=np.array([frames[i][1] for i in sel]), cams=CAMS, fitted_on=np.array(a.takes), axes=AX)
    print(f'{t}: IoU/cam {np.nanmean(io[sel], 0).round(3)} (2px tol {np.nanmean(io2[sel], 0).round(3)})')
if len(a.takes) > 1:
    np.savez(f'{OUT}/session_table_pose.npz', T_world_obj=T, dh=p[3], iou=np.nanmean(io, 0), iou_tol2px=np.nanmean(io2, 0), fitted_on=np.array(a.takes), axes=AX)
out = f'{OUT}/{a.takes[0]}'
# debug overlay
tiles = []
for c in CAMS:
    f = frames[len(frames) // 2]; im = ims[(c, f)].copy(); m = masks.get((c, f))
    if m is not None: mm = cv2.resize(m.astype(np.uint8), (IMG_W, IMG_H)) > 0; im[mm] = (0.5 * im[mm] + [0, 100, 0]).astype(np.uint8)
    r = render(cams[c], T, p[3], (IMG_H, IMG_W), 1.0)
    cs, _ = cv2.findContours(r.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(im, cs, -1, (255, 0, 255), 2)
    tiles.append(cv2.resize(im, (640, 360)))
cv2.imwrite(f'{out}/table_fit.jpg', np.hstack(tiles)); print('wrote', f'{out}/table_pose.npz')
