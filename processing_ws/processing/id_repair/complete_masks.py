"""Fill per-camera actor-mask gaps left after ID repair (e.g. MaMMA never tracked an actor in one camera, or
SAM2 lost them), using the actor's 3D track from the other cameras.

For each camera where an actor is missing in > MIN_GAP frames, run SAM2 video segmentation with BOTH actors as
separate objects: actors are prompted with their existing (repaired) masks at keyframes, and the missing actor is
prompted with a box projected from its 3D torso track (a person-sized vertical cylinder). Only frames that were
missing get a new mask, and only if the SAM2 mask is plausible (inside the projected box, sane area).
Usage: python complete_masks.py --take_dir <repaired ma_masks take dir> --videos <dir> --calib <yaml> [--min_gap 10]
Writes masks in place (adds mask_XXXX_YY.png files) and completion_report.json.
"""
import os as _rlp_os  # portable paths: see paths.env.example
_RLP_ROOT = _rlp_os.environ.get('RLP_ROOT') or _rlp_os.path.normpath(_rlp_os.path.join(_rlp_os.path.dirname(_rlp_os.path.abspath(__file__)), '../../..'))
import argparse, glob, json, os, re, shutil, sys, tempfile, cv2, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from repair_mask_ids import load_calib
from sam2.build_sam import build_sam2_video_predictor

M = f'{_RLP_ROOT}/mamma'
R_BODY, H_BODY = 0.32, 1.95
KEY_STRIDE = 8


def person_box(cam, p, hw=(720, 1280)):
    ang = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    ring = np.c_[R_BODY * np.cos(ang), R_BODY * np.sin(ang), np.zeros(12)]
    X = np.vstack([ring + [p[0], p[1], 0.0], ring + [p[0], p[1], H_BODY]])
    Xc = (X - cam['C']) @ cam['R']
    if (Xc[:, 2] < 0.2).any(): return None
    u = Xc @ cam['K'].T; u = u[:, :2] / u[:, 2:]
    x0, y0 = np.clip(u.min(0), 0, [hw[1] - 1, hw[0] - 1]); x1, y1 = np.clip(u.max(0), 0, [hw[1] - 1, hw[0] - 1])
    if x1 - x0 < 10 or y1 - y0 < 10: return None
    return np.array([x0, y0, x1, y1], np.float32)


def clean_masks(take_dir, cams, traj):
    """Drop disconnected mask pieces that lie outside the actor's projected 3D body box (e.g. a bystander that
    MaMMA's SAM2 merged into an actor's mask). Returns number of pieces removed per camera."""
    removed = {}
    for c in sorted(cams):
        removed[c] = 0
        for p in glob.glob(f'{take_dir}/{c}/masks/mask_*_*.png'):
            f, i = map(int, re.search(r'mask_(\d+)_(\d+)\.png$', p).groups())
            if f >= len(traj): continue
            b = person_box(cams[c], traj[f, i - 1])
            if b is None: continue
            m = cv2.imread(p, 0) > 0; n, lab, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8))
            if n <= 2: continue
            pad = 0.25 * (b[2] - b[0]); keep = np.zeros(n, bool)
            for j in range(1, n):
                cx, cy = cen[j]
                keep[j] = st[j, 4] < 300 or (b[0] - pad < cx < b[2] + pad and b[1] - pad < cy < b[3] + pad)
            if keep[1:].all(): continue
            if not keep[1:].any(): keep[1 + np.argmax(st[1:, 4])] = True   # never empty a mask entirely
            removed[c] += int((~keep[1:]).sum())
            cv2.imwrite(p, (keep[lab] & m).astype(np.uint8) * 255)
    return removed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--take_dir', required=True); ap.add_argument('--videos', required=True); ap.add_argument('--calib', required=True)
    ap.add_argument('--min_gap', type=int, default=10)
    a = ap.parse_args()
    cams = load_calib(a.calib); traj = np.load(f'{a.take_dir}/actor_traj_world.npy')   # (n, n_people, 3) torso centres
    n, npeople, _ = traj.shape; report = {}
    report['cleaned_pieces'] = clean_masks(a.take_dir, cams, traj); print('cleaned pieces', report['cleaned_pieces'])
    pred = None
    for c in sorted(cams):
        mdir = f'{a.take_dir}/{c}/masks'
        have = {k: set() for k in range(npeople)}
        for p in glob.glob(f'{mdir}/mask_*_*.png'):
            f, i = map(int, re.search(r'mask_(\d+)_(\d+)\.png$', p).groups()); have[i - 1].add(f)
        missing = {k: [f for f in range(n) if f not in have[k]] for k in range(npeople)}
        todo = [k for k in range(npeople) if len(missing[k]) > a.min_gap]
        if not todo: continue
        if pred is None:
            pred = build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_l.yaml', f'{M}/data/weights/sam2/sam2.1_hiera_large.pt', device='cuda')
        tmp = tempfile.mkdtemp(prefix=f'cm_{c}_'); cap = cv2.VideoCapture(f'{a.videos}/{c}.mp4'); f = 0
        while True:
            ok, im = cap.read()
            if not ok: break
            cv2.imwrite(f'{tmp}/{f:05d}.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 95]); f += 1
        boxes = {k: {f: person_box(cams[c], traj[f, k]) for f in range(n)} for k in range(npeople)}
        added = {k: 0 for k in range(npeople)}
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            st = pred.init_state(tmp, offload_video_to_cpu=True, offload_state_to_cpu=True)
            for k in range(npeople):
                for f in range(0, n, KEY_STRIDE):
                    if f in have[k]:
                        m = cv2.imread(f'{mdir}/mask_{f:04d}_{k + 1:02d}.png', 0) > 0
                        if m.sum() > 500: pred.add_new_mask(st, frame_idx=f, obj_id=k + 1, mask=m)
                    elif k in todo and boxes[k][f] is not None:
                        # skip keyframes where the other actor's box heavily overlaps (ambiguous prompt)
                        b = boxes[k][f]; amb = False
                        for j in range(npeople):
                            if j == k or boxes[j][f] is None: continue
                            o = boxes[j][f]; iw = max(0, min(b[2], o[2]) - max(b[0], o[0])); ih = max(0, min(b[3], o[3]) - max(b[1], o[1]))
                            if iw * ih > 0.5 * (b[2] - b[0]) * (b[3] - b[1]): amb = True
                        if not amb: pred.add_new_points_or_box(st, frame_idx=f, obj_id=k + 1, box=b)
            out = {}
            for f, ids, logits in pred.propagate_in_video(st):
                out[f] = {int(i): (logits[j, 0] > 0).cpu().numpy() for j, i in enumerate(ids)}
            pred.reset_state(st)
        shutil.rmtree(tmp); torch.cuda.empty_cache()
        for k in todo:
            for f in missing[k]:
                m = out.get(f, {}).get(k + 1)
                b = boxes[k][f]
                if m is None or b is None or m.sum() < 800: continue
                ys, xs = np.nonzero(m); cx, cy = xs.mean(), ys.mean()
                pad = 0.15 * (b[2] - b[0])
                if not (b[0] - pad < cx < b[2] + pad and b[1] - pad < cy < b[3] + pad): continue
                if m.sum() > 3 * (b[2] - b[0]) * (b[3] - b[1]): continue
                cv2.imwrite(f'{mdir}/mask_{f:04d}_{k + 1:02d}.png', (m * 255).astype(np.uint8)); added[k] += 1
        report[c] = {f'actor{k + 1}': dict(missing=len(missing[k]), filled=added[k]) for k in todo}
        print(c, report[c])
    json.dump(report, open(f'{a.take_dir}/completion_report.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
