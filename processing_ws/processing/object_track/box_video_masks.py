"""SAM2 video segmentation of the box in every camera, prompted on frame 0 by the projected rest-pose cuboid.

Usage: python box_video_masks.py --videos <dir with cam_*.mp4> --calib <yaml> --box_spec <json>
                                 --rest_pose <npz> --out <dir>
Writes <out>/<cam>/%04d.png (uint8 0/255) and <out>/<cam>_score.npy (per-frame SAM object score).
"""
import os as _rlp_os  # portable paths: see paths.env.example
_RLP_ROOT = _rlp_os.environ.get('RLP_ROOT') or _rlp_os.path.normpath(_rlp_os.path.join(_rlp_os.path.dirname(_rlp_os.path.abspath(__file__)), '../../..'))
import argparse, os, sys, shutil, tempfile, json, cv2, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'id_repair')); from repair_mask_ids import load_calib
from sam2.build_sam import build_sam2_video_predictor

M = f'{_RLP_ROOT}/mamma'


def cuboid_corners(dims, T):
    L, W, H = dims
    loc = np.array([[sx * L / 2, sy * W / 2, sz * H / 2] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    return loc @ T[:3, :3].T + T[:3, 3]


def project_hull_mask(cam, X, hw=(720, 1280)):
    u = ((X - cam['C']) @ cam['R']) @ cam['K'].T; u = u[:, :2] / u[:, 2:]
    m = np.zeros(hw, np.uint8); cv2.fillConvexPoly(m, cv2.convexHull(u.astype(np.float32)).astype(np.int32), 1)
    return m.astype(bool)


def main():
    ap = argparse.ArgumentParser()
    for k in ('videos', 'calib', 'box_spec', 'rest_pose', 'out'): ap.add_argument('--' + k, required=True)
    a = ap.parse_args()
    cams = load_calib(a.calib); dims = json.load(open(a.box_spec))['dims_m']; T0 = np.load(a.rest_pose)['T_world_obj']
    X0 = cuboid_corners(dims, T0)
    pred = build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_l.yaml', f'{M}/data/weights/sam2/sam2.1_hiera_large.pt', device='cuda')
    for c in sorted(cams):
        tmp = tempfile.mkdtemp(prefix=f'boxjpg_{c}_')
        cap = cv2.VideoCapture(f'{a.videos}/{c}.mp4'); n = 0
        while True:
            ok, im = cap.read()
            if not ok: break
            cv2.imwrite(f'{tmp}/{n:05d}.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 95]); n += 1
        prompt = project_hull_mask(cams[c], X0)
        od = f'{a.out}/{c}'; os.makedirs(od, exist_ok=True); scores = np.zeros(n)
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            st = pred.init_state(tmp, offload_video_to_cpu=True, offload_state_to_cpu=True)
            pred.add_new_mask(st, frame_idx=0, obj_id=1, mask=prompt)
            for f, ids, logits in pred.propagate_in_video(st):
                lg = logits[0, 0].float().cpu().numpy(); m = lg > 0
                scores[f] = float(lg[m].mean()) if m.any() else float(lg.max())
                cv2.imwrite(f'{od}/{f:04d}.png', (m * 255).astype(np.uint8))
            pred.reset_state(st)
        np.save(f'{a.out}/{c}_score.npy', scores); shutil.rmtree(tmp)
        areas = [int((cv2.imread(f'{od}/{f:04d}.png', 0) > 0).sum()) for f in range(0, n, max(1, n // 8))]
        print(f'{c}: {n} frames, prompt area {int(prompt.sum())}, sampled mask areas {areas}')
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
