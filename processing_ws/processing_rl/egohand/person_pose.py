"""2D people (YOLO pose, COCO-17) in an ego video, on the frames EgoHand predicted on. Used to tell the wearer's hands from
other people's: the wearer is never a detected person in their own head-mounted view (only forearms are visible), so an
EgoHand hand whose wrist sits on a detected person's wrist belongs to someone else.

  conda activate mamma
  python person_pose.py --video <EgoCam_X.MP4> --results out/EgoCam_X --out out/EgoCam_X/persons.npz [--frames A B]
Output: frames (F,), kp (F, P, 17, 3) [u, v, conf] padded with 0, box (F, P, 5) [x1, y1, x2, y2, conf].
"""
import argparse

import cv2
import numpy as np
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument('--video', required=True)
ap.add_argument('--results', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--frames', type=int, nargs=2, default=None, help='only this ego frame range [A, B)')
ap.add_argument('--model', default='yolo11x-pose.pt')
ap.add_argument('--pmax', type=int, default=8)
ap.add_argument('--sequential', action='store_true', help='decode every frame in order instead of seeking (for clips cut with '
                'ffmpeg select whose timestamps do not start at 0: OpenCV seeks fail on them)')
a = ap.parse_args()

fr = set()
for side in ('left', 'right'):
    fr |= {int(x) for x in np.load(f'{a.results}/{side}_results.npz')['frame_names']}
fr = sorted(f for f in fr if a.frames is None or a.frames[0] <= f < a.frames[1])
model = YOLO(a.model)
cap = cv2.VideoCapture(a.video)
KP = np.zeros((len(fr), a.pmax, 17, 3), np.float32)
BX = np.zeros((len(fr), a.pmax, 5), np.float32)
pos = -1
for i, f in enumerate(fr):
    if a.sequential:   # pos = next frame the decoder returns (starts at 0)
        pos = max(pos, 0)
        while pos < f and cap.grab(): pos += 1
    elif pos != f:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, img = cap.read()
    pos = f + 1
    if not ok:
        continue
    r = model(img, verbose=False, conf=0.25)[0]
    if r.keypoints is None or len(r.boxes) == 0:
        continue
    n = min(a.pmax, len(r.boxes))
    KP[i, :n, :, :2] = r.keypoints.xy[:n].cpu().numpy()
    KP[i, :n, :, 2] = r.keypoints.conf[:n].cpu().numpy() if r.keypoints.conf is not None else 1
    BX[i, :n, :4] = r.boxes.xyxy[:n].cpu().numpy()
    BX[i, :n, 4] = r.boxes.conf[:n].cpu().numpy()
    if i % 500 == 0:
        print(f'{i}/{len(fr)} frame {f}: {n} people', flush=True)
np.savez(a.out, frames=np.array(fr), kp=KP, box=BX)
print('wrote', a.out, len(fr), 'frames')
