"""print clip frames (inside the takes) whose EgoHand wrist row (upright view) lies in [v0, v1), subsampled to n, for a hand.
python wrist_frames.py <results dir> <kb4> <left|right> v0 v1 n"""
import sys, json, numpy as np, cv2
res, kb4, s, v0, v1, n = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6])
T = [(30, 263), (397, 640), (750, 966), (1067, 1310), (1749, 2100)]
kb = json.load(open(kb4)); K = np.array(kb['camera_matrix']['matrix_3x3']); D = np.array(kb['distortion_coefficients']).reshape(4, 1)
R = np.load(f'{res}/{s}_results.npz', allow_pickle=True); fr = np.array([int(x) for x in R['frame_names']])
X = (R['joints'] + R['cam_t'][:, None]).astype(float)
uv, _ = cv2.fisheye.projectPoints(np.ascontiguousarray(X[:, 0]).reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D); uv = uv.reshape(-1, 2)
m = np.zeros(len(fr), bool)
for a, b in T: m |= (fr >= a) & (fr < b)
sel = fr[m & (uv[:, 1] >= v0) & (uv[:, 1] < v1)]
print(' '.join(map(str, sel[np.linspace(0, len(sel) - 1, min(n, len(sel))).astype(int)])) if len(sel) else '')
