"""QC contact sheet for one ego clip: boxes (left blue, right red) and optionally EgoHand SOMA-25 keypoints projected with KB4.
python qc_sheet.py --clip clips/EgoCam_C_t29_33.mp4 --frames 10 50 ... --out qc/x.jpg [--boxes bboxes/EgoCam_C_t29_33]
                   [--results out/EgoCam_C_t29_33 --kb4 ../intrinsics_EgoCam_C_kb4.json] [--labels 'take_31 k3' ...] [--cols 4]
Frames are clip frames. Colors: left = blue, right = red (boxes thin, skeleton thick); text = box label / EgoHand hand.
"""
import argparse, json, os
import cv2
import numpy as np

BONES = [(0, 1), (1, 2), (2, 3), (3, 4)] + [(a, b) for s in (5, 10, 15, 20) for a, b in ((0, s), (s, s + 1), (s + 1, s + 2), (s + 2, s + 3), (s + 3, s + 4))]
COL = {'left': (255, 120, 0), 'right': (0, 0, 255)}

ap = argparse.ArgumentParser()
ap.add_argument('--clip', required=True); ap.add_argument('--frames', type=int, nargs='+', required=True)
ap.add_argument('--out', required=True); ap.add_argument('--boxes'); ap.add_argument('--results'); ap.add_argument('--kb4')
ap.add_argument('--labels', nargs='*'); ap.add_argument('--cols', type=int, default=4); ap.add_argument('--scale', type=float, default=0.4)
ap.add_argument('--persons', help='persons.npz (person_pose.py): draw YOLO person boxes (green; thick = counts as a real person) and wrists')
ap.add_argument('--keep', help='optional npz with per-hand kept clip frames (keys left, right): skeletons not kept are drawn dashed-grey')
a = ap.parse_args()
B = {}
if a.boxes:
    stem = os.path.basename(a.boxes.rstrip('/'))
    for s in ('left', 'right'):
        p = f'{a.boxes}/{stem}_{s}_bbox.json'
        B[s] = {int(k): v for k, v in json.load(open(p)).items()} if os.path.exists(p) else {}
KP = {}
if a.results:
    kb = json.load(open(a.kb4)); KM = np.array(kb['camera_matrix']['matrix_3x3'], float); KD = np.array(kb['distortion_coefficients'], float).reshape(4, 1)
    for s in ('left', 'right'):
        R = np.load(f'{a.results}/{s}_results.npz', allow_pickle=True)
        if 'joints' not in R.files: KP[s] = {}; continue
        X = (R['joints'] + R['cam_t'][:, None]).astype(np.float64)
        uv, _ = cv2.fisheye.projectPoints(X.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), KM, KD)
        uv = uv.reshape(len(X), 25, 2)
        KP[s] = {int(f): uv[i] for i, f in enumerate(R['frame_names'])}
keep = None
if a.keep:
    K = np.load(a.keep); keep = {s: set(K[s].tolist()) for s in ('left', 'right')}
PP = None
if a.persons:
    Pz = np.load(a.persons); PP = {int(f): (Pz['kp'][i], Pz['box'][i]) for i, f in enumerate(Pz['frames'])}
cap = cv2.VideoCapture(a.clip)
tiles = []
for n, f in enumerate(a.frames):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, img = cap.read()
    if not ok: img = np.zeros((1080, 1920, 3), np.uint8)
    if PP is not None and f in PP:
        kp, bx = PP[f]
        for j in range(len(bx)):
            if bx[j, 4] <= 0: continue
            real = (kp[j, :7, 2] > 0.5).sum() >= 2
            cv2.rectangle(img, (int(bx[j, 0]), int(bx[j, 1])), (int(bx[j, 2]), int(bx[j, 3])), (0, 220, 0), 8 if real else 2)
            for w in (9, 10):
                if kp[j, w, 2] > 0.3: cv2.circle(img, (int(kp[j, w, 0]), int(kp[j, w, 1])), 18, (0, 220, 0), 4)
    for s in ('left', 'right'):
        b = B.get(s, {}).get(f)
        if b is not None:
            cx, cy, sz = b; h = sz / 2
            cv2.rectangle(img, (int(cx - h), int(cy - h)), (int(cx + h), int(cy + h)), COL[s], 3)
            cv2.putText(img, 'box ' + s[0].upper(), (int(cx - h), int(cy - h) - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.6, COL[s], 4)
        p = KP.get(s, {}).get(f)
        if p is not None:
            kept = keep is None or f in keep[s]
            c = COL[s] if kept else (160, 160, 160)
            for i, j in BONES:
                cv2.line(img, tuple(int(x) for x in p[i]), tuple(int(x) for x in p[j]), c, 6 if kept else 3)
            cv2.circle(img, tuple(int(x) for x in p[0]), 14, c, -1)
            cv2.putText(img, s[0].upper() + ('' if kept else ' (rej)'), (int(p[0][0]) + 16, int(p[0][1])), cv2.FONT_HERSHEY_SIMPLEX, 2, c, 5)
    lab = a.labels[n] if a.labels and n < len(a.labels) else ''
    cv2.putText(img, f'k{f} {lab}', (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 255, 255), 5)
    tiles.append(cv2.resize(img, None, fx=a.scale, fy=a.scale))
while len(tiles) % a.cols: tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[i:i + a.cols]) for i in range(0, len(tiles), a.cols)]
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
cv2.imwrite(a.out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
print('wrote', a.out)
