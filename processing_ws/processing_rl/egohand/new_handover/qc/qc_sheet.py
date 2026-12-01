"""QC for take_05 EgoHand: conf stats per window + image sheet of ego frames with hand_kp_cam projected (KB4)."""
import os as _rlp_os  # portable paths: see paths.env.example
_RLP_ROOT = _rlp_os.environ.get('RLP_ROOT') or _rlp_os.path.normpath(_rlp_os.path.join(_rlp_os.path.dirname(_rlp_os.path.abspath(__file__)), '../../../../..'))
import json, sys, os
import cv2, numpy as np
B = f'{_RLP_ROOT}/processing_ws/processing_rl'
W = f'{B}/egohand/new_handover'
rng = json.load(open(f'{W}/clips/ranges.json'))
KS = {c: [int(x) for x in v.split(',')] for c, v in (p.split('=') for p in sys.argv[1].split(';'))} if len(sys.argv) > 1 else \
     {'C': [6, 14, 22, 30, 38, 46, 54, 62], 'H': [84, 100, 110, 121, 140, 170, 210, 245]}
out = sys.argv[2] if len(sys.argv) > 2 else f'{W}/qc/take05_sheet.jpg'
EDGES = [(0, 1), (1, 2), (2, 3), (3, 4)] + [(a, b) for s in (5, 10, 15, 20) for a, b in [(0, s), (s, s+1), (s+1, s+2), (s+2, s+3), (s+3, s+4)]]
FC = [(255, 0, 255)] * 4 + [(0, 0, 255)] * 5 + [(0, 200, 0)] * 5 + [(255, 128, 0)] * 5 + [(0, 255, 255)] * 5
exp = np.load(f'{B}/export/new_hand_over_test/take_05.npz', allow_pickle=True)['exo_frames']
rows = []
for c in 'CH':
    H = np.load(f'{W}/takes/take_05/hand_EgoCam_{c}.npz')
    assert np.array_equal(H['exo_frames'], exp), 'exo_frames mismatch'
    kb = json.load(open(f'{B}/egohand/intrinsics_EgoCam_{c}_kb4.json'))
    KM = np.array(kb['camera_matrix']['matrix_3x3'], float); KD = np.array(kb['distortion_coefficients'], float).reshape(4, 1)
    cap = cv2.VideoCapture(f'{W}/clips/EgoCam_{c}_take05.mp4'); frames = []   # sequential decode: seeking fails on these clips
    while True:
        ok, im = cap.read()
        if not ok: break
        frames.append(im)
    tiles = []
    for k in KS[c]:
        cf = int(H['ego_frames'][k]) - rng[f'EgoCam_{c}'][0]
        img = frames[cf].copy()
        for h, s in enumerate('LR'):
            P = H['hand_kp_cam'][k, h]
            if not np.isfinite(P).all(): continue
            uv = cv2.fisheye.projectPoints(P.reshape(-1, 1, 3).astype(np.float64), np.zeros(3), np.zeros(3), KM, KD)[0].reshape(-1, 2)
            cf_ = float(H['hand_conf'][k, h]); th = 4 if cf_ > 0.5 else 1
            for e, (a, b) in enumerate(EDGES):
                col = (0, 0, 255) if a == 0 and False else (255, 0, 255) if b <= 4 else (0, 0, 255) if b <= 9 else (0, 200, 0) if b <= 14 else (255, 128, 0) if b <= 19 else (0, 255, 255)
                cv2.line(img, tuple(np.int32(uv[a])), tuple(np.int32(uv[b])), col, th)
            cv2.circle(img, tuple(np.int32(uv[0])), 10, (255, 255, 255), -1)
            cv2.putText(img, f'{s} c{cf_:.2f} p{H["partner"][k, h]:.1f}', tuple(np.int32(uv[0]) + [12, 0]), 0, 1.6, (255, 255, 255), 4)
        cv2.putText(img, f'{c} k={k} exo={int(H["exo_frames"][k])}', (20, 70), 0, 2.2, (0, 255, 255), 5)
        tiles.append(cv2.resize(img, (640, 360)))
    rows.append(np.hstack(tiles[:4])); rows.append(np.hstack(tiles[4:8]))
cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85]); print('wrote', out)
