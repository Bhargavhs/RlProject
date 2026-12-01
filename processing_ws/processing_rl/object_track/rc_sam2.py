"""Stage 2: SAM2 video masks of the robot per cam. Prompts = box of the rendered rest pose at the start / end rest
frames (rest.npz), only where actors cover < 40 % of it. Fixed crop per cam = bbox of the rest renders and all palm
projections, + margin. Output <take>/sam2/<cam>/%04d.png (full frame), <take>/sam2/<cam>_score.npy
Usage (cwd mamma): python rc_sam2.py take_XX"""
import sys, os, shutil, tempfile, numpy as np, cv2, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rc_common import *
from sam2.build_sam import build_sam2_video_predictor
take = sys.argv[1]; out = f'{OUT}/{take}'; R = np.load(f'{out}/rest.npz')
cams = load_calib(CALIB); J, dz, _ = load_take(take); P = palms(J); N = J.shape[1]
pred = build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_l.yaml', f'{M}/data/weights/sam2/sam2.1_hiera_large.pt', device='cuda')
for c in CAMS:
    rs = [render(cams[c], R['T_start']), render(cams[c], R['T_end'])]
    pts = [np.argwhere(r)[:, ::-1] for r in rs] + [project(cams[c], P.reshape(-1, 3))[0]]
    allp = np.concatenate(pts); x0, y0 = np.clip(allp.min(0) - 120, 0, None).astype(int); x1, y1 = np.minimum(allp.max(0) + 120, [IMG_W, IMG_H]).astype(int)
    od = f'{out}/sam2/{c}'; os.makedirs(od, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=f'rc_{c}_'); cap = cv2.VideoCapture(f'{UND}/{take}/{c}.mp4')
    for f in range(N):
        ok, im = cap.read(); assert ok; cv2.imwrite(f'{tmp}/{f:05d}.jpg', im[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 95])
    def pick(thr):
      keys = []
      for T, frames in ((R['T_start'], R['start_frames']), (R['T_end'], R['end_frames'])):
        m = render(cams[c], T)
        for f in frames:
            occ = actor_occ(take, c, int(f)) > 0
            if (m & occ).sum() / m.sum() < thr:
                ys, xs = np.nonzero(m); keys.append((int(f), np.array([xs.min() - x0 - 4, ys.min() - y0 - 4, xs.max() - x0 + 4, ys.max() - y0 + 4], np.float32)))
      return keys
    keys = pick(0.4) or pick(0.65)
    print(f'{c}: crop {x1 - x0}x{y1 - y0}, keys {[k for k, _ in keys]}', flush=True)
    masks = {}; scores = np.zeros(N)
    if keys:
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            off = torch.cuda.mem_get_info()[0] / 2 ** 30 < 4 + 0.02 * N
            st = pred.init_state(tmp, offload_video_to_cpu=off, offload_state_to_cpu=off)
            for f, bx in keys: pred.add_new_points_or_box(st, frame_idx=f, obj_id=1, box=bx)
            k0 = min(k for k, _ in keys)
            for rev in (False, True):
                for f, ids, lg in pred.propagate_in_video(st, start_frame_idx=k0, reverse=rev):
                    l = lg[0, 0].float().cpu().numpy(); m = l > 0; masks[f] = m; scores[f] = float(l[m].mean()) if m.any() else float(l.max())
            pred.reset_state(st)
    for f in range(N):
        full = np.zeros((IMG_H, IMG_W), np.uint8)
        if f in masks: full[y0:y1, x0:x1] = masks[f] * 255
        cv2.imwrite(f'{od}/{f:04d}.png', full)
    np.save(f'{out}/sam2/{c}_score.npy', scores); shutil.rmtree(tmp); torch.cuda.empty_cache()
    a = np.array([masks[f].sum() if f in masks else 0 for f in range(N)])
    print(f'{c}: area p10/p50/p90 {np.percentile(a, [10, 50, 90]).round(0)}, empty {int((a == 0).sum())}', flush=True)
