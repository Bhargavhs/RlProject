"""6-DoF track of the pedestal table while two people carry it (RL_Project carry_table_test).

fit_table.py fits ONE static floor pose (x, y, yaw, dh). Here the table moves, so every frame gets a full pose
(x, y, z, roll, pitch, yaw); the telescoping top offset dh is shared per take.
Stages (cwd mamma/segmentation for the SAM2 config; env RL_SESSION=carry_table_test):
 1. prior from the SMPL-X palms: while the 4 palms are close to each other at hand height, the top centre is
    their mean, +x (long side) points from C's palm pair to H's (or +y: see --held_edges), the top height
    is the palms' mean height (thumb on top, fingers under: palm at the edge); other frames are interpolated.
 2. SAM2 video masks per cam, box + point prompts from the rendered prior on keyframes where the projected
    table is not mostly covered by actors.
 3. per-frame fit: occlusion-aware silhouette IoU (actor pixels outside the table mask = unknown) over the cams at
    quarter resolution, warm-started from the previous frame (Nelder-Mead on the 6 pose params), plus a weak pull
    to the palm prior. dh: fitted on the keyframes first (7 params), then fixed to the median.
 4. smoothing (Savitzky-Golay on position and rotation vector relative to the take-median orientation).
Output <OUT>/<take>/table_traj.npz: T_world_obj (N,4,4) (object frame: table_common docstring), dh, iou (N,ncam),
  iou_raw_fit (N,ncam), prior_T (N,4,4), held (N,) all 4 palms at the table, fps, exo_frames.
Usage: RL_SESSION=carry_table_test python track_table.py take_05 [--every 8] [--no_sam2]
"""
import os, sys, glob, argparse, shutil, tempfile, time
import cv2, numpy as np, torch
from scipy.optimize import minimize
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation as Rot
from bt_common import *
from table_common import render, parts_posed

ap = argparse.ArgumentParser(); ap.add_argument('take'); ap.add_argument('--every', type=int, default=8)
ap.add_argument('--no_sam2', action='store_true', help='reuse existing sam2 masks')
ap.add_argument('--w_prior', type=float, default=0.02, help='cost per metre of distance from the palm prior')
ap.add_argument('--w_hand', type=float, default=4.0, help='cost per metre of a held palm beyond --hand_tol from its short edge of the top')
ap.add_argument('--held_edges', default='long', choices=['long', 'short'], help='which edges the actors clamp (carry_table_test take_05: long, facing each other across the 0.52 m depth)')
ap.add_argument('--hand_tol', type=float, default=0.04)
ap.add_argument('--rounds', type=int, default=2, help='SAM2 prompt / fit rounds (round 2+ prompts from the fitted pose)')
ap.add_argument('--rest_margin', type=float, default=0.03, help='resting (casters on the floor, level) wins if its cost is within this of the free fit')
ap.add_argument('--scale', type=float, default=0.25, help='fit resolution')
a = ap.parse_args()
cams = load_calib(CALIB); out = f'{OUT}/{a.take}'; os.makedirs(out, exist_ok=True)
E = np.load(f'{EXPORT}/{a.take}.npz'); J = E['joints']; N = J.shape[1]
TOP_Z = 0.832      # mesh top height (dh = 0)

# ------------------------------------------------------------------ 1. palm prior
P = palms(J)                                     # (2 actors, 2 hands, N, 3)
pc = P.reshape(4, N, 3).mean(0)
spread = np.linalg.norm(P.reshape(4, N, 3) - pc, axis=-1).max(0)
held = (spread < 0.75) & (P[..., 2].min((0, 1)) > 0.35) & (P[..., 2].max((0, 1)) < 1.2)
x_dir = P[1].mean(0) - P[0].mean(0); x_dir[:, 2] = 0; x_dir /= np.linalg.norm(x_dir, axis=-1, keepdims=True)
idx = np.flatnonzero(held)
assert len(idx) > 10, f'only {len(idx)} held frames'
yaw = np.unwrap(np.arctan2(x_dir[:, 1], x_dir[:, 0]))
interp = lambda v: np.interp(np.arange(N), idx, v[idx])
prior_p = np.stack([interp(pc[:, 0]), interp(pc[:, 1]), interp(pc[:, 2])], 1)
prior_yaw = interp(yaw) - (np.pi / 2 if a.held_edges == 'long' else 0.0)   # C->H along object +y (long edges) or +x (short)
print(f'{a.take}: {N} frames, held {held.sum()} ({held.mean():.0%}); palm-centre height while held p10/50/90 '
      f'{np.percentile(pc[held, 2], [10, 50, 90]).round(3)}', flush=True)


def make_T6(p, dh):
    """p = (x, y, z_top, rx, ry, yaw): top-centre position and orientation -> T_world_obj (origin at floor level)."""
    R = Rot.from_euler('zyx', [p[5], p[4], p[3]]).as_matrix()
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = np.asarray(p[:3]) - R @ [0, 0, TOP_Z + dh]; return T


# ------------------------------------------------------------------ frames + actor occlusion masks
S = a.scale; HS, WS_ = int(IMG_H * S), int(IMG_W * S)


def occ_full(c, f):
    o = np.zeros((IMG_H, IMG_W), np.uint8)
    for p in glob.glob(f'{ACTOR_MASKS}/{a.take}/{c}/masks/mask_{f:04d}_*.png'): o |= (cv2.imread(p, 0) > 0).astype(np.uint8)
    return o


occ_s = {(c, f): cv2.resize(cv2.dilate(occ_full(c, f), np.ones((7, 7), np.uint8)), (WS_, HS), interpolation=cv2.INTER_NEAREST) > 0
         for c in CAMS for f in range(N)}


# ------------------------------------------------------------------ 2. SAM2 video masks (prompted from per-frame poses)
mdir = f'{out}/sam2_masks'


def run_sam2(poses_T, dh_p, frames):
    from sam2.build_sam import build_sam2_video_predictor
    pred = build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_l.yaml', f'{M}/data/weights/sam2/sam2.1_hiera_large.pt', device='cuda')
    for c in CAMS:
        od = f'{mdir}/{c}'; os.makedirs(od, exist_ok=True); tmp = tempfile.mkdtemp(prefix=f'tbl_{c}_')
        cap = cv2.VideoCapture(f'{UND}/{a.take}/{c}.mp4')
        for f in range(N):
            ok, im = cap.read(); assert ok, (c, f); cv2.imwrite(f'{tmp}/{f:05d}.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        keys, last = [], -10 ** 9
        for f in frames:
            if f - last < a.every: continue
            T = poses_T[f]; r = render(cams[c], T, dh_p, (IMG_H, IMG_W), 1.0)
            if r.sum() < 2000: continue
            of = occ_full(c, f) > 0; vis = r & ~of
            if vis.sum() < 0.4 * r.sum(): continue
            ys, xs = np.nonzero(r); box = np.array([xs.min(), ys.min(), xs.max(), ys.max()], np.float32)
            pos = []
            for k, X in parts_posed(T, dh_p).items():
                if not k.startswith(('wood_top', 'column')): continue
                u, _ = project(cams[c], X.mean(0)); ui = u.astype(int)
                if 0 <= ui[0] < IMG_W and 0 <= ui[1] < IMG_H and not of[ui[1], ui[0]] and r[ui[1], ui[0]]: pos.append(u)
            neg = []
            for k in range(J.shape[0]):
                for j in (0, 3, 6, 9, 12, 15, 16, 17, 18, 19, 4, 5, 7, 8):
                    u, _ = project(cams[c], J[k, f, j])
                    if 0 <= u[0] < IMG_W and 0 <= u[1] < IMG_H and not r[int(u[1]), int(u[0])]: neg.append(u)
            keys.append((f, box, pos, neg)); last = f
        print(f'{c}: {len(keys)} keyframes {[k[0] for k in keys]}', flush=True)
        masks = {}
        if keys:
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                off = torch.cuda.mem_get_info()[0] / 2 ** 30 < 6 + 0.02 * N
                st = pred.init_state(tmp, offload_video_to_cpu=off, offload_state_to_cpu=off)
                for f, box, pos, neg in keys:
                    pts = np.array(pos + neg, np.float32).reshape(-1, 2); lab = np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(np.int32)
                    pred.add_new_points_or_box(st, frame_idx=int(f), obj_id=1, box=box, points=pts if len(pts) else None, labels=lab if len(pts) else None)
                for rev in (False, True):
                    for f, ids, lg in pred.propagate_in_video(st, start_frame_idx=int(keys[0][0]), reverse=rev):
                        masks[f] = lg[0, 0].float().cpu().numpy() > 0
                pred.reset_state(st)
        for f in range(N):
            cv2.imwrite(f'{od}/{f:04d}.png', (masks[f] * 255).astype(np.uint8) if f in masks else np.zeros((IMG_H, IMG_W), np.uint8))
        shutil.rmtree(tmp); torch.cuda.empty_cache()
    del pred; torch.cuda.empty_cache()


def load_masks():
    return {(c, f): cv2.resize(cv2.imread(f'{mdir}/{c}/{f:04d}.png', 0), (WS_, HS), interpolation=cv2.INTER_NEAREST) > 0 for c in CAMS for f in range(N)}


# ------------------------------------------------------------------ 3. per-frame fit
HX, HY, THK = 0.426, 0.26, 0.031                 # top half length (short edges at x = +-HX), half depth, thickness
WHEELS = np.array([[sx * 0.316, sy * 0.239, 0.0] for sx in (-1, 1) for sy in (-1, 1)])   # caster contact points (mesh)
tm = None


def ious(T, dh, f):
    out = np.full(len(CAMS), np.nan)
    for j, c in enumerate(CAMS):
        b = tm[(c, f)]
        if b.sum() < 50: continue                   # SAM2 lost it in this cam
        r = render(cams[c], T, dh, (HS, WS_), S); v = b | ~occ_s[(c, f)]; u = ((r & v) | b).sum()
        out[j] = (r & b).sum() / u if u else 0
    return out


def hand_edge(T, dh, f):
    """Clamp grip: each held palm lies at its actor's short edge of the top (C and H at opposite ends)."""
    Ri, ti = T[:3, :3].T, -T[:3, :3].T @ T[:3, 3]
    pl = P[:, :, f] @ Ri.T + ti                                   # (2, 2, 3) object frame
    ax = 1 if a.held_edges == 'long' else 0                       # object axis normal to the held edges
    sC = np.sign(pl[0, :, ax].mean() - pl[1, :, ax].mean()) or 1.0  # C on the + side if C's palms are further along it
    z0 = TOP_Z + dh - THK / 2; d = 0.0
    for k, sg in ((0, sC), (1, -sC)):
        for h in range(2):
            q = pl[k, h]
            e = np.array([np.clip(q[0], -HX, HX), sg * HY, z0]) if ax == 1 else np.array([sg * HX, np.clip(q[1], -HY, HY), z0])
            d += max(0.0, np.linalg.norm(q - e) - a.hand_tol)
    return d


def cost(p, dh, f, p_prev):
    T_ = make_T6(p, dh); io = ious(T_, dh, f)
    sil = 1 - np.nanmean(io) if not np.all(np.isnan(io)) else 1.0
    pri = a.w_hand * hand_edge(T_, dh, f) + a.w_prior * np.linalg.norm(p[:3] - prior_p[f]) if held[f] else 0.0
    tilt = max(0.0, np.hypot(p[3], p[4]) - np.radians(25))          # people don't tip it over
    wz = (WHEELS @ T_[:3, :3].T + T_[:3, 3])[:, 2]
    floor = np.clip(-0.01 - wz, 0, None).sum() * 20                  # casters not below the floor
    sm = 0.0 if p_prev is None else np.linalg.norm(p[:3] - p_prev[:3]) * 0.05 + np.abs(p[3:] - p_prev[3:]).sum() * 0.01
    return sil + pri + 2 * tilt + floor + sm


def fit_frame(f, p0, dh, p_prev, free_dh=False):
    if free_dh:
        g = lambda q: cost(q[:6], q[6], f, p_prev) + 2.0 * max(0, abs(q[6]) - 0.25)
        s = np.r_[p0, dh]; step = np.r_[0.04, 0.04, 0.03, 0.06, 0.06, 0.12, 0.03]
    else:
        g = lambda q: cost(q, dh, f, p_prev); s = np.asarray(p0, float); step = np.r_[0.03, 0.03, 0.02, 0.04, 0.04, 0.08]
    r = minimize(g, s, method='Nelder-Mead', options=dict(xatol=2e-4, fatol=1e-4, maxiter=500,
                 initial_simplex=np.vstack([s, s + np.diag(step)])))
    return r.x, r.fun


def track(init_pose, dh):
    kf = idx[np.linspace(0, len(idx) - 1, min(8, len(idx))).round().astype(int)]
    if dh is None:   # dh from keyframes (both yaw hypotheses: the table is ~180 deg symmetric)
        dhs = []
        for f in kf:
            best = None
            for dyaw in ((0, np.pi) if init_pose is None else (0,)):
                p0 = np.r_[prior_p[f], 0, 0, prior_yaw[f] + dyaw] if init_pose is None else init_pose[f]
                x, v = fit_frame(f, p0, -0.086, None, free_dh=True)
                if best is None or v < best[1]: best = (x, v)
            dhs.append(best[0][6]); print(f'  keyframe {f}: cost {best[1]:.3f} dh {best[0][6]:+.3f} pose {best[0][:6].round(3)}', flush=True)
        dh = float(np.median(dhs)); print(f'dh = {dh:+.3f} m (keyframes {np.round(dhs, 3)}) [{time.time() - t0:.0f} s]', flush=True)
    start = int(kf[len(kf) // 2]); pose = np.zeros((N, 6)); val = np.zeros(N); best = None
    resting[:] = False
    for dyaw in ((0, np.pi) if init_pose is None else (0,)):
        p0 = np.r_[prior_p[start], 0, 0, prior_yaw[start] + dyaw] if init_pose is None else init_pose[start]
        x, v = fit_frame(start, p0, dh, None)
        if best is None or v < best[1]: best = (x, v)
    pose[start], val[start] = best
    for rng in (range(start + 1, N), range(start - 1, -1, -1)):
        prev = pose[start].copy()
        for f in rng:
            p0 = prev.copy() if init_pose is None else 0.5 * (prev + init_pose[f])
            if held[f] and init_pose is None: p0[:3] = 0.5 * prev[:3] + 0.5 * prior_p[f]
            pose[f], val[f] = fit_frame(f, p0, dh, prev)
            # resting hypothesis: level, casters on the floor -> top at TOP_Z + dh; only x, y, yaw free
            zr = TOP_Z + dh
            g = lambda q: cost(np.r_[q[0], q[1], zr, 0.0, 0.0, q[2]], dh, f, prev)
            s0 = np.r_[pose[f][0], pose[f][1], pose[f][5]]
            rr = minimize(g, s0, method='Nelder-Mead', options=dict(xatol=2e-4, fatol=1e-4, maxiter=300,
                          initial_simplex=np.vstack([s0, s0 + np.diag([0.02, 0.02, 0.05])])))
            if rr.fun <= val[f] + a.rest_margin:
                pose[f], val[f] = np.r_[rr.x[0], rr.x[1], zr, 0.0, 0.0, rr.x[2]], rr.fun; resting[f] = True
            prev = pose[f]
            if f % 50 == 0: print(f'  f{f}: cost {val[f]:.3f} pose {pose[f].round(3)} [{time.time() - t0:.0f} s]', flush=True)
    return pose, val, dh


def smooth(pose, val, dh):
    w = min(11, N // 2 * 2 - 1)
    R_all = Rot.from_euler('zyx', pose[:, [5, 4, 3]])
    R_med = Rot.from_matrix(R_all[np.argmin(val)].as_matrix())
    rv = (R_med.inv() * R_all).as_rotvec()
    pos_s = savgol_filter(pose[:, :3], w, 2, axis=0); rv_s = savgol_filter(rv, w, 2, axis=0)
    R_s = (R_med * Rot.from_rotvec(rv_s)).as_matrix()
    T = np.tile(np.eye(4), (N, 1, 1)); T[:, :3, :3] = R_s; T[:, :3, 3] = pos_s - R_s @ np.r_[0, 0, TOP_Z + dh]
    return T, pos_s


t0 = time.time()
resting = np.zeros(N, bool)
init, dh = None, None
prior_T = np.stack([make_T6([*prior_p[f], 0, 0, prior_yaw[f]], -0.086) for f in range(N)])
for rnd in range(a.rounds):
    if not (a.no_sam2 and rnd == 0):
        if rnd == 0: run_sam2(prior_T, -0.086, idx)
        else: run_sam2(T, dh, range(N))
    tm = load_masks()
    pose, val, dh = track(init, None if rnd == 0 else dh)
    T, pos_s = smooth(pose, val, dh)
    init = pose
    iou = np.array([ious(T[f], dh, f) for f in range(N)])
    he = np.array([hand_edge(T[f], dh, f) / 4 + a.hand_tol for f in range(N)])
    print(f'round {rnd}: IoU/cam {np.nanmean(iou, 0).round(3)}; held-palm to edge mean (approx) {np.median(he[held]):.3f} m [{time.time() - t0:.0f} s]', flush=True)
iou_fit = np.array([ious(make_T6(pose[f], dh), dh, f) for f in range(N)])
tilt = np.degrees(np.arccos(np.clip(T[:, 2, 2], -1, 1)))
wz = np.einsum('nij,kj->nki', T[:, :3, :3], WHEELS)[..., 2] + T[:, None, 2, 3]
np.savez(f'{out}/table_traj.npz', T_world_obj=T, dh=dh, iou=iou, iou_raw_fit=iou_fit, prior_T=prior_T, held=held,
         fps=float(E['fps']), exo_frames=E['exo_frames'], cams=CAMS, wheel_z=wz, resting=resting,
         axes='object frame = table.obj rotated +90 deg about x: +x long side, +y depth, +z up, origin mesh origin (floor level); top at z = 0.832 + dh')
print(f'FINAL IoU/cam mean {np.nanmean(iou, 0).round(3)} (raw fit {np.nanmean(iou_fit, 0).round(3)}); top z p5/50/95 '
      f'{np.percentile(pos_s[:, 2], [5, 50, 95]).round(3)}; lowest caster z p5/50/95 {np.percentile(wz.min(1), [5, 50, 95]).round(3)}; '
      f'tilt p50/95/max {np.percentile(tilt, [50, 95, 100]).round(1)} deg; dh {dh:+.3f} [{time.time() - t0:.0f} s]')
