"""Per-frame person instance masks (YOLO12x boxes -> SAM2.1-L image predictor, box prompt), no tracking (2026-11-28).

Why: on carry_table_4_agent_test MaMMA's ma_masks (SAM2 video tracking + YOLO/CLIP cross-camera ID matching) gave
duplicate tracks of one person (cam_1), missed a person entirely and collapsed 3 IDs onto one person (cam_2) with 4
people. Identity is done afterwards in 3D by repair_mask_ids.py, which only needs per-frame instances, so a per-frame
detector is enough. Output layout = ma_masks take dir: <out>/cam_X/masks/mask_{frame:04d}_{i:02d}.png (i arbitrary per
frame), other files copied from --like (an ma_masks take dir of the same take).

  python det_masks.py --videos <data/<ds>/<take>/videos> --out <ma_masks/<tag>/<ds>/<take>> --like <ma_masks/rl_raw/...>
"""
import os as _rlp_os  # portable paths: see paths.env.example
_RLP_ROOT = _rlp_os.environ.get('RLP_ROOT') or _rlp_os.path.normpath(_rlp_os.path.join(_rlp_os.path.dirname(_rlp_os.path.abspath(__file__)), '../../../..'))
import argparse, os, shutil, sys
import cv2, numpy as np, torch

M = f'{_RLP_ROOT}/mamma'
ap = argparse.ArgumentParser()
ap.add_argument('--videos', required=True); ap.add_argument('--out', required=True); ap.add_argument('--like', required=True)
ap.add_argument('--conf', type=float, default=0.35); ap.add_argument('--min_h', type=int, default=120, help='min box height px')
a = ap.parse_args()
from ultralytics import YOLO  # noqa: E402
sys.path.insert(0, f'{M}/segmentation')
from sam2.build_sam import build_sam2  # noqa: E402
from sam2.sam2_image_predictor import SAM2ImagePredictor  # noqa: E402

yolo = YOLO(f'{M}/data/weights/yolo/yolo12x.pt')
cwd = os.getcwd(); os.chdir(M)
sam = SAM2ImagePredictor(build_sam2('configs/sam2.1/sam2.1_hiera_l.yaml', f'{M}/data/weights/sam2/sam2.1_hiera_large.pt', device='cuda'))
os.chdir(cwd)
if os.path.exists(a.out): shutil.rmtree(a.out)
shutil.copytree(a.like, a.out, ignore=shutil.ignore_patterns('masks', 'masked_outputs', 'masks.npy', 'DONE', 'anchor_visualizations'))
for c in sorted(f[:-4] for f in os.listdir(a.videos) if f.startswith('cam_') and f.endswith('.mp4')):
    od = f'{a.out}/{c}/masks'; os.makedirs(od, exist_ok=True)
    cap = cv2.VideoCapture(f'{a.videos}/{c}.mp4'); f = 0; counts = []
    while True:
        ok, im = cap.read()
        if not ok: break
        r = yolo.predict(im, classes=[0], conf=a.conf, verbose=False)[0]
        boxes = r.boxes.xyxy.cpu().numpy(); boxes = boxes[(boxes[:, 3] - boxes[:, 1]) >= a.min_h]
        n = 0
        if len(boxes):
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                sam.set_image(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
                masks, _, _ = sam.predict(box=boxes, multimask_output=False)
            masks = masks.reshape(len(boxes), *masks.shape[-2:]) > 0
            for i, m in enumerate(masks):
                x0, y0, x1, y1 = boxes[i].astype(int); keep = np.zeros_like(m); keep[max(0, y0):y1, max(0, x0):x1] = True
                m = m & keep                                              # clip to the box (no spill onto neighbours)
                if m.sum() < 1500: continue
                n += 1; cv2.imwrite(f'{od}/mask_{f:04d}_{n:02d}.png', m.astype(np.uint8) * 255)
        counts.append(n); f += 1
    print(c, 'frames', f, 'instances per frame min/median/max', min(counts), int(np.median(counts)), max(counts), flush=True)
open(f'{a.out}/DONE', 'w').close()
