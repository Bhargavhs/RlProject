"""Gravity check from vertical structure: vanishing point of near-vertical line segments (truss posts, door frames) in
the undistorted exo frames -> world-up direction per camera, compared with the calib's world z (2026-11-26).
Usage: python vertical_vp.py <undistorted take dir> <calib yaml> [frame]
"""
import os as _rlp_os  # portable paths: see paths.env.example
_RLP_ROOT = _rlp_os.environ.get('RLP_ROOT') or _rlp_os.path.normpath(_rlp_os.path.join(_rlp_os.path.dirname(_rlp_os.path.abspath(__file__)), '../../../..'))
import sys, cv2, numpy as np
sys.path.insert(0, f'{_RLP_ROOT}/processing_ws/processing/id_repair')
from repair_mask_ids import load_calib
und, calib = sys.argv[1], sys.argv[2]; fr = int(sys.argv[3]) if len(sys.argv) > 3 else 0
cams = load_calib(calib); ups = []
for c in ('cam_1', 'cam_2', 'cam_3'):
    cap = cv2.VideoCapture(f'{und}/{c}.mp4'); cap.set(cv2.CAP_PROP_POS_FRAMES, fr); ok, im = cap.read()
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    segs = cv2.createLineSegmentDetector(0).detect(g)[0].reshape(-1, 4)
    K, R = cams[c]['K'], cams[c]['R']          # R: cam -> world (X_world = R X_cam + C)
    zc = R.T @ np.array([0, 0, 1.0])            # current world up in the camera frame
    Ki = np.linalg.inv(K)
    # each segment -> plane normal through the camera centre; the vertical direction v satisfies n . v = 0
    p1 = (Ki @ np.c_[segs[:, :2], np.ones(len(segs))].T).T; p2 = (Ki @ np.c_[segs[:, 2:], np.ones(len(segs))].T).T
    n = np.cross(p1, p2); n /= np.linalg.norm(n, axis=1, keepdims=True)
    L = np.linalg.norm(segs[:, :2] - segs[:, 2:], axis=1)
    ang = np.degrees(np.abs(np.arcsin(np.clip(n @ zc, -1, 1))))  # angle between the segment's plane and the current up
    sel = (L > 60) & (ang < 8)                  # long and roughly vertical under the current calib
    v = zc.copy()
    for _ in range(10):                         # IRLS: v = smallest right singular vector of the selected normals
        r = np.abs(n[sel] @ v); w = L[sel] / np.maximum(r, 0.003)
        _, _, Vt = np.linalg.svd(n[sel] * np.sqrt(w)[:, None]); v = Vt[-1] * np.sign(Vt[-1] @ zc)
        keep = np.abs(n @ v) < np.sin(np.radians(2)); sel = (L > 60) & keep
    vw = R @ v; ups.append(vw)
    print(f'{c}: {sel.sum()} vertical segments (of {len(segs)}); image-vertical up in world {vw.round(4)}, angle to world z {np.degrees(np.arccos(vw[2])):.2f} deg')
    vis = im.copy()
    for s in segs[sel].astype(int): cv2.line(vis, tuple(s[:2]), tuple(s[2:]), (0, 0, 255), 2)
    cv2.imwrite(f'{_RLP_ROOT}/processing_ws/processing_rl/new_handover/work/peek/vvp_{c}.jpg', cv2.resize(vis, (960, 540)))
u = np.mean(ups, 0); u /= np.linalg.norm(u)
print(f'mean up in world {u.round(4)} -> tilt {np.degrees(np.arccos(u[2])):.2f} deg; slope dz/dx {-u[0]/u[2]:+.4f} dz/dy {-u[1]/u[2]:+.4f}  (floor plane with this normal)')
