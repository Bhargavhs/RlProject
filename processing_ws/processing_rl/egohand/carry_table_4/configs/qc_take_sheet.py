"""QC sheet from a converted take file (takes/take_XX/hand_EgoCam_X.npz): hand_kp_cam projected with the RAW camera's KB4 onto the
RAW-orientation clip (so R tests the rot180 back-transform). Confident (hand_conf > 0.5) hands in colour (left blue, right red),
low-confidence ones grey with their conf, partner-flagged ones marked 'P'.
python qc_take_sheet.py <take npz> <clip (raw orientation)> <kb4 (raw)> <clip start raw frame A> <out.jpg> [n=8] [first last (fractions)]
"""
import sys
import cv2
import numpy as np

BONES = [(0, 1), (1, 2), (2, 3), (3, 4)] + [(a, b) for s in (5, 10, 15, 20) for a, b in ((0, s), (s, s + 1), (s + 1, s + 2), (s + 2, s + 3), (s + 3, s + 4))]
f, clip, kb4, A, out = sys.argv[1:6]; A = int(A); n = int(sys.argv[6]) if len(sys.argv) > 6 else 8
lo, hi = (float(sys.argv[7]), float(sys.argv[8])) if len(sys.argv) > 8 else (0.0, 1.0)
import json
kb = json.load(open(kb4)); K = np.array(kb['camera_matrix']['matrix_3x3'], float); D = np.array(kb['distortion_coefficients'], float).reshape(4, 1)
d = np.load(f); N = len(d['exo_frames'])
idx = np.linspace(lo * (N - 1), hi * (N - 1), n).round().astype(int)
cap = cv2.VideoCapture(clip); tiles = []
for i in idx:
    k = int(d['ego_frames'][i]) - A
    cap.set(cv2.CAP_PROP_POS_FRAMES, k); ok, img = cap.read()
    if not ok: img = np.zeros((1080, 1920, 3), np.uint8)
    for h, col in ((0, (255, 120, 0)), (1, (0, 0, 255))):
        P = d['hand_kp_cam'][i, h].astype(np.float64)
        if not np.isfinite(P).all(): continue
        uv, _ = cv2.fisheye.projectPoints(np.ascontiguousarray(P).reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D); uv = uv.reshape(-1, 2)
        c = d['hand_conf'][i, h]; good = c > 0.5
        cc = col if good else (170, 170, 170)
        for a, b in BONES: cv2.line(img, tuple(int(x) for x in uv[a]), tuple(int(x) for x in uv[b]), cc, 6 if good else 3)
        cv2.circle(img, tuple(int(x) for x in uv[0]), 14, cc, -1)
        lab = 'LR'[h] + ('' if good else f' {c:.1f}') + (' P' if d['partner'][i, h] > 0.5 else '')
        cv2.putText(img, lab, (int(uv[0, 0]) + 16, int(uv[0, 1])), cv2.FONT_HERSHEY_SIMPLEX, 2, cc, 5)
    cv2.putText(img, f"exo {int(d['exo_frames'][i])} ({i / (N - 1):.0%}) k{k}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 255), 5)
    tiles.append(cv2.resize(img, None, fx=0.4, fy=0.4))
while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(out, np.vstack([np.hstack(tiles[j:j + 4]) for j in range(0, len(tiles), 4)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
print('wrote', out)
