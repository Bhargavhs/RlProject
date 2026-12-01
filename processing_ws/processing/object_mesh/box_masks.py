"""Open-vocab box detection (YOLO-World) + SAM2 masks per camera, with multi-view geometric selection.

Per frame, keep up to MAX_CAND detections per camera, then choose one candidate per camera (or drop a camera)
so that the mask-centroid rays triangulate to a single point inside the capture area near the floor. This
rejects other boxes in the room (e.g. on desks) when the real box is occluded in some view.
Usage: python box_masks.py <video dir> <out dir> <frame list comma-sep> [--calib yaml] [--prompt text]
"""
import os as _rlp_os  # portable paths: see paths.env.example
_RLP_ROOT = _rlp_os.environ.get('RLP_ROOT') or _rlp_os.path.normpath(_rlp_os.path.join(_rlp_os.path.dirname(_rlp_os.path.abspath(__file__)), '../../..'))
import argparse, itertools, os, sys, cv2, numpy as np, torch
from ultralytics import YOLOWorld
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'id_repair'))
from repair_mask_ids import load_calib

M = f'{_RLP_ROOT}/mamma'
DEFAULT_CALIB = f'{M}/configs/examples/calib/multiagent_26_7_8_refined.yaml'
MAX_CAND, AREA_XY, Z_MAX = 5, 3.0, 0.6
RES_OK = 0.08          # m; mean centroid-ray distance accepted for a consistent selection


def tri(rays):
    A = np.zeros((3, 3)); b = np.zeros(3)
    for o, d in rays:
        P = np.eye(3) - np.outer(d, d); A += P; b += P @ o
    X = np.linalg.solve(A, b)
    res = np.mean([np.linalg.norm((X - o) - ((X - o) @ d) * d) for o, d in rays])
    return X, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('vdir'); ap.add_argument('out'); ap.add_argument('frames')
    ap.add_argument('--calib', default=DEFAULT_CALIB); ap.add_argument('--prompt', default='cardboard box')
    a = ap.parse_args(); frames = [int(f) for f in a.frames.split(',')]; os.makedirs(a.out, exist_ok=True)
    cams = load_calib(a.calib); names = sorted(cams)
    det = YOLOWorld(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'yolov8x-worldv2.pt')); det.set_classes([a.prompt])
    sam = SAM2ImagePredictor(build_sam2('configs/sam2.1/sam2.1_hiera_l.yaml', f'{M}/data/weights/sam2/sam2.1_hiera_large.pt', device='cuda'))
    caps = {c: cv2.VideoCapture(f'{a.vdir}/{c}.mp4') for c in names}
    for f in frames:
        cand, ims = {}, {}
        for c in names:
            caps[c].set(1, f); im = caps[c].read()[1]; ims[c] = im; cand[c] = []
            r = det.predict(im, conf=0.05, verbose=False)[0]
            if len(r.boxes) == 0: continue
            b = r.boxes.xyxy.cpu().numpy(); s = r.boxes.conf.cpu().numpy(); order = np.argsort(-s)[:MAX_CAND]
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                sam.set_image(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
                for k in order:
                    m = sam.predict(box=b[k][None], multimask_output=False)[0][0] > 0
                    if m.sum() < 200: continue
                    ys, xs = np.nonzero(m); cam = cams[c]
                    d = cam['R'] @ np.linalg.solve(cam['K'], [xs.mean(), ys.mean(), 1.0]); d /= np.linalg.norm(d)
                    cand[c].append(dict(mask=m, box=b[k], conf=float(s[k]), ray=(cam['C'], d)))
        # choose one candidate (or None) per camera: most cameras, then lowest residual, then confidence
        best = None
        opts = [list(range(len(cand[c]))) + [None] for c in names]
        for combo in itertools.product(*opts):
            used = [(c, cand[c][i]) for c, i in zip(names, combo) if i is not None]
            if len(used) < 2: continue
            X, res = tri([u['ray'] for _, u in used])
            if res > RES_OK or abs(X[0]) > AREA_XY or abs(X[1]) > AREA_XY or not (-0.05 < X[2] < Z_MAX): continue
            key = (len(used), -res + 0.01 * sum(u['conf'] for _, u in used))
            if best is None or key > best[0]: best = (key, combo, X, res)
        if best is None:
            print(f'frame {f}: no geometrically consistent selection'); continue
        _, combo, X, res = best
        for c, i in zip(names, combo):
            if i is None: print(f'{c} {f} dropped (no consistent candidate among {len(cand[c])})'); continue
            u = cand[c][i]; m = u['mask']
            cv2.imwrite(f'{a.out}/{c}_{f:04d}.png', (m * 255).astype(np.uint8))
            vis = ims[c].copy(); vis[m] = (0.5 * vis[m] + [0, 0, 127]).astype(np.uint8)
            for j, o in enumerate(cand[c]):
                col = (0, 255, 255) if j == i else (128, 128, 128)
                cv2.rectangle(vis, tuple(o['box'][:2].astype(int)), tuple(o['box'][2:].astype(int)), col, 2)
            cv2.putText(vis, f'{u["conf"]:.2f}', tuple(u['box'][:2].astype(int)), 0, 1, (0, 255, 255), 2)
            cv2.imwrite(f'{a.out}/vis_{c}_{f:04d}.jpg', vis)
            print(f'{c} {f} conf {u["conf"]:.2f} area {int(m.sum())} n_det {len(cand[c])} (chosen {i})')
        print(f'frame {f}: triangulated box centroid {X.round(3)}, residual {res * 100:.1f} cm')


if __name__ == '__main__':
    main()
