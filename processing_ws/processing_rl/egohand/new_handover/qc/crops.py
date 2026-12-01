"""Zoomed crops around EgoHand hands (all kept predictions, conf shown) for the take_05 hold frames."""
import os as _rlp_os  # portable paths: see paths.env.example
_RLP_ROOT = _rlp_os.environ.get('RLP_ROOT') or _rlp_os.path.normpath(_rlp_os.path.join(_rlp_os.path.dirname(_rlp_os.path.abspath(__file__)), '../../../../..'))
import json, sys
import cv2, numpy as np
W = f'{_RLP_ROOT}/processing_ws/processing_rl/egohand/new_handover'
rng = json.load(open(f'{W}/clips/ranges.json'))
spec = [x.split(':') for x in sys.argv[1].split()]   # "C:24:R H:150:R ..."
out = sys.argv[2]
EDGES = [(0, 1), (1, 2), (2, 3), (3, 4)] + [(a, b) for s in (5, 10, 15, 20) for a, b in [(0, s), (s, s+1), (s+1, s+2), (s+2, s+3), (s+3, s+4)]]
def col(b): return (255, 0, 255) if b <= 4 else (0, 0, 255) if b <= 9 else (0, 200, 0) if b <= 14 else (255, 128, 0) if b <= 19 else (0, 255, 255)
vids = {}
tiles = []
for c, k, hs in spec:
    k = int(k); h = 'LR'.index(hs)
    if c not in vids:
        cap = cv2.VideoCapture(f'{W}/clips/EgoCam_{c}_take05.mp4'); fr = []
        while True:
            ok, im = cap.read()
            if not ok: break
            fr.append(im)
        vids[c] = fr
    H = np.load(f'{W}/takes/take_05/hand_EgoCam_{c}.npz')
    kb = json.load(open(f'{W}/../intrinsics_EgoCam_{c}_kb4.json')); KM = np.array(kb['camera_matrix']['matrix_3x3'], float); KD = np.array(kb['distortion_coefficients'], float).reshape(4, 1)
    img = vids[c][int(H['ego_frames'][k]) - rng[f'EgoCam_{c}'][0]].copy()
    raw = img.copy()
    P = H['hand_kp_cam'][k, h]
    if not np.isfinite(P).all(): print('no hand', c, k, hs); continue
    uv = cv2.fisheye.projectPoints(P.reshape(-1, 1, 3).astype(float), np.zeros(3), np.zeros(3), KM, KD)[0].reshape(-1, 2)
    for a, b in EDGES: cv2.line(img, tuple(np.int32(uv[a])), tuple(np.int32(uv[b])), col(b), 2)
    for i in (4, 9, 14): cv2.circle(img, tuple(np.int32(uv[i])), 5, col(i), -1)
    cx, cy = np.int32(uv.mean(0)); r = 200
    x0, y0 = np.clip(cx - r, 0, 1920 - 2 * r), np.clip(cy - r, 0, 1080 - 2 * r)
    a_ = raw[y0:y0 + 2 * r, x0:x0 + 2 * r]; b_ = img[y0:y0 + 2 * r, x0:x0 + 2 * r]
    t = np.hstack([a_, b_]).copy()
    cv2.putText(t, f'{c} k={k} {hs} c{H["hand_conf"][k, h]:.2f}', (8, 30), 0, 1.0, (0, 255, 255), 2)
    tiles.append(t)
rows = [np.hstack(tiles[i:i + 2]) if len(tiles[i:i + 2]) == 2 else np.hstack([tiles[i], np.zeros_like(tiles[i])]) for i in range(0, len(tiles), 2)]
cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85]); print('wrote', out)
