"""Stage 2: SAM2 video masks of the bottle per cam, box-prompted on keyframes from the stage-1 silhouette fit.

Colour masks are spotty under shading, so the stage-1 (colour) fit is used only to place SAM2 box prompts: on frames
where that fit agrees with the colour mask (IoU >= --min_iou) and the bottle is not hidden behind an actor, the
projected bottle hull's bbox is a box prompt, at most one per --every frames. SAM2 runs on a fixed per-cam crop around
the actors (bottle ~2x larger than at full frame), forward from the first keyframe and backward to frame 0.
Output <take>/sam2_masks/<cam>/%04d.png (full frame, 0/255), <take>/sam2_masks/<cam>_score.npy
Usage: python bottle_sam2.py take_XX [--every 12] [--min_iou 0.6]   (cwd must be mamma/segmentation for the sam2 cfg)
"""
import sys, os, glob, shutil, tempfile, argparse, cv2, numpy as np, torch
from bt_common import *
from sam2.build_sam import build_sam2_video_predictor

ap = argparse.ArgumentParser(); ap.add_argument('take'); ap.add_argument('--every', type=int, default=12)
ap.add_argument('--min_iou', type=float, default=0.6)
ap.add_argument('--prompts', default='fit', choices=['fit', 'det'], help='det: keyframe boxes = stage-0 detector boxes seen in all 3 cams (detect_bottle.py --det yolo), no stage-1 fit needed')
a = ap.parse_args()
out = f'{OUT}/{a.take}'; cams = load_calib(CALIB)
D = np.load(f'{out}/detect.npz')
if a.prompts == 'fit': R = np.load(f'{out}/bottle_track_raw.npz'); T = R['T_world_obj']; N = len(T)
else: N = len(D['X'])
P = silhouette_points()
pred = build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_l.yaml', f'{M}/data/weights/sam2/sam2.1_hiera_large.pt', device='cuda')
for ci, c in enumerate(CAMS):
    x0, y0, x1, y1 = D[f'crop_{c}']; od = f'{out}/sam2_masks/{c}'; os.makedirs(od, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=f'btl_{c}_'); cap = cv2.VideoCapture(f'{UND}/{a.take}/{c}.mp4')
    for f in range(N):
        ok, im = cap.read(); assert ok
        cv2.imwrite(f'{tmp}/{f:05d}.jpg', im[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 95])
    # keyframes (strict: no actor overlap; fallback when a cam gets < 3: up to 50% overlap, higher colour IoU)
    def pick_det(max_occ, min_sup):
        keys = []; last = -10 ** 9
        for f in range(N):
            if D['support'][f] < min_sup or D[f'blob_{c}'][f, 0] < 0: continue
            bx, by, bw, bh = D[f'blob_{c}'][f]
            bx = np.array([bx - 3, by - 3, bx + bw + 3, by + bh + 3], float) - [x0, y0, x0, y0]
            occ = np.zeros((y1 - y0, x1 - x0), np.uint8)
            for p in glob.glob(f'{ACTOR_MASKS}/{a.take}/{c}/masks/mask_{f:04d}_*.png'): occ |= (cv2.imread(p, 0)[y0:y1, x0:x1] > 0).astype(np.uint8)
            xa, ya, xb, yb = np.clip(bx, 0, [x1 - x0, y1 - y0, x1 - x0, y1 - y0]).astype(int)
            if occ[ya:yb, xa:xb].mean() > max_occ if yb > ya and xb > xa else True: continue
            if f - last >= a.every: keys.append((f, bx)); last = f
        return keys

    def pick(max_occ, min_iou):
        if a.prompts == 'det':
            return pick_det(max_occ + 0.15, 3) or pick_det(max_occ + 0.35, 2)
        keys = []; last = -10 ** 9
        for f in range(N):
            if R['iou'][f, ci] < min_iou or R['vis_weight'][f, ci] < 1: continue
            u, _ = project(cams[c], P @ T[f, :3, :3].T + T[f, :3, 3])
            bx = np.r_[u.min(0) - 4, u.max(0) + 4] - [x0, y0, x0, y0]
            occ = np.zeros((y1 - y0, x1 - x0), np.uint8)
            for p in glob.glob(f'{ACTOR_MASKS}/{a.take}/{c}/masks/mask_{f:04d}_*.png'): occ |= (cv2.imread(p, 0)[y0:y1, x0:x1] > 0).astype(np.uint8)
            hull = np.zeros_like(occ); cv2.fillConvexPoly(hull, cv2.convexHull((u - [x0, y0]).astype(np.float32)).astype(np.int32), 1)
            if (hull & occ).sum() > max_occ * hull.sum(): continue
            if f - last >= a.every: keys.append((f, bx)); last = f
        return keys
    keys = pick(0.15, a.min_iou)
    if len(keys) < 3:
        k2 = pick(0.5, max(a.min_iou, 0.7))
        if len(k2) > len(keys): print(f'{c}: strict keyframes {len(keys)} -> relaxed {len(k2)}'); keys = k2
    print(f'{c}: crop {x1 - x0}x{y1 - y0}, {len(keys)} keyframes {[k for k, _ in keys]}', flush=True)
    masks = {}; scores = np.zeros(N)
    if keys:
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            free_gb = torch.cuda.mem_get_info()[0] / 2 ** 30      # GPU is shared: offload frames if tight
            off = free_gb < 4 + 0.015 * N
            st = pred.init_state(tmp, offload_video_to_cpu=off, offload_state_to_cpu=off)
            for f, bx in keys: pred.add_new_points_or_box(st, frame_idx=f, obj_id=1, box=bx.astype(np.float32))
            for rev in (False, True):
                for f, ids, lg in pred.propagate_in_video(st, start_frame_idx=keys[0][0], reverse=rev):
                    l = lg[0, 0].float().cpu().numpy(); m = l > 0
                    masks[f] = m; scores[f] = float(l[m].mean()) if m.any() else float(l.max())
            pred.reset_state(st)
    for f in range(N):
        full = np.zeros((IMG_H, IMG_W), np.uint8)
        if f in masks: full[y0:y1, x0:x1] = masks[f] * 255
        cv2.imwrite(f'{od}/{f:04d}.png', full)
    np.save(f'{out}/sam2_masks/{c}_score.npy', scores); shutil.rmtree(tmp); torch.cuda.empty_cache()
    print(f'{c}: mask area p10/p50/p90 {np.percentile([m.sum() for m in masks.values()] or [0], [10, 50, 90]).round(0)}', flush=True)
