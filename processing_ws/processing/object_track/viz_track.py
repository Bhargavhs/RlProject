"""Ad-hoc: wireframe contact sheet + per-frame stats for a box trajectory.
Usage: python viz_track.py <traj npz> <videos dir> <calib yaml> <out png> [ncols]"""
import sys, os, cv2, numpy as np
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'id_repair')); from repair_mask_ids import load_calib
from track_box import corners_local
tr, vdir, calib, out = sys.argv[1:5]; ncol = int(sys.argv[5]) if len(sys.argv) > 5 else 8
d = np.load(tr); T = d['T_world_obj']; n = len(T); cams = load_calib(calib); loc = corners_local(d['dims'])
E = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count('1') == 1]
rows = []
for c in sorted(cams):
    cap = cv2.VideoCapture(f'{vdir}/{c}.mp4'); tiles = []
    for f in np.linspace(0, n - 1, ncol).astype(int):
        cap.set(1, f); im = cap.read()[1]; X = loc @ T[f, :3, :3].T + T[f, :3, 3]
        u = ((X - cams[c]['C']) @ cams[c]['R']) @ cams[c]['K'].T; u = (u[:, :2] / u[:, 2:]).astype(int)
        for i, j in E: cv2.line(im, tuple(u[i]), tuple(u[j]), (0, 255, 0), 3)
        ax = np.array([[0, 0, 0], [0.2, 0, 0]]) @ T[f, :3, :3].T + T[f, :3, 3]   # +x axis (long side) in red
        ua = ((ax - cams[c]['C']) @ cams[c]['R']) @ cams[c]['K'].T; ua = (ua[:, :2] / ua[:, 2:]).astype(int)
        cv2.arrowedLine(im, tuple(ua[0]), tuple(ua[1]), (0, 0, 255), 3)
        cv2.putText(im, f'{c} f{f} iou {d["iou"][f, sorted(cams).index(c)]:.2f}', (10, 50), 0, 1.4, (255, 255, 255), 3)
        tiles.append(cv2.resize(im, (480, 270)))
    rows.append(np.hstack(tiles))
cv2.imwrite(out, np.vstack(rows))
v = np.linalg.norm(np.diff(T[:, :3, 3], axis=0), axis=1) * 30
w = np.array([np.linalg.norm(Rot.from_matrix(T[i, :3, :3].T @ T[i + 1, :3, :3]).as_rotvec()) for i in range(n - 1)]) * 30
acc = np.linalg.norm(np.diff(T[:, :3, 3], 2, axis=0), axis=1) * 900
print(f'speed max {v.max():.2f} m/s, ang speed max {np.degrees(w.max()):.0f} deg/s (frame {w.argmax()}), '
      f'accel p95 {np.percentile(acc, 95):.1f} max {acc.max():.1f} m/s^2')
print('frames with ang speed > 180 deg/s:', np.where(np.degrees(w) > 180)[0].tolist())
