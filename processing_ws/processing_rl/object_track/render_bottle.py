"""Overlay video: refined bottle silhouette (magenta outline), SAM2 mask (tint), palms (C green / H orange),
holder label, and the table pose (cyan wireframe edges) if <take>/table_pose.npz exists. 3 cams side by side, cropped.
Usage: python render_bottle.py take_XX [out.mp4]"""
import sys, os, subprocess, cv2, numpy as np
from bt_common import *
take = sys.argv[1]; outp = sys.argv[2] if len(sys.argv) > 2 else f'{OUT}/../renders/{take}_bottle_track.mp4'
cams = load_calib(CALIB); D = np.load(f'{OUT}/{take}/detect.npz'); B = np.load(f'{OUT}/{take}/bottle_traj.npz')
T, hold = B['T_world_obj'], B['holder']; N = len(T); P = silhouette_points()
PALM = palms(np.load(f'{EXPORT}/{take}.npz')['joints'])
tab = None
if os.path.exists(f'{OUT}/{take}/table_pose.npz'):
    from table_common import table_edges
    tp = np.load(f'{OUT}/{take}/table_pose.npz'); tab = table_edges(tp['T_world_obj'], float(tp['dh']))
caps = {c: cv2.VideoCapture(f'{UND}/{take}/{c}.mp4') for c in CAMS}
H_OUT = 540
ff = None; lab = {-1: 'none', 0: 'C', 1: 'H', 2: 'C+H'}
for f in range(N):
    tiles = []
    for c in CAMS:
        ok, im = caps[c].read()
        mp = f'{OUT}/{take}/sam2_masks/{c}/{f:04d}.png'
        if os.path.exists(mp):
            m = cv2.imread(mp, 0) > 0; im[m] = (0.6 * im[m] + [60, 60, 0]).astype(np.uint8)
        if tab is not None:
            for p, q in tab:
                (u, d) = project(cams[c], np.stack([p, q]))
                if (d > 0.2).all(): cv2.line(im, tuple(u[0].astype(int)), tuple(u[1].astype(int)), (255, 255, 0), 1, cv2.LINE_AA)
        u, _ = project(cams[c], P @ T[f, :3, :3].T + T[f, :3, 3])
        cv2.polylines(im, [cv2.convexHull(u.astype(np.float32)).astype(np.int32)], True, (255, 0, 255), 2, cv2.LINE_AA)
        a0, _ = project(cams[c], np.stack([T[f, :3, 3], T[f, :3, 3] + 0.3 * T[f, :3, 2]]))
        cv2.line(im, tuple(a0[0].astype(int)), tuple(a0[1].astype(int)), (0, 0, 255), 1, cv2.LINE_AA)
        for k, col in ((0, (0, 220, 0)), (1, (0, 140, 255))):
            for h in (0, 1):
                v, _ = project(cams[c], PALM[k, h, f]); cv2.circle(im, tuple(v.astype(int)), 5, col, -1)
        x0, y0, x1, y1 = D[f'crop_{c}']; cr = im[y0:y1, x0:x1]
        cr = cv2.resize(cr, (int(cr.shape[1] * H_OUT / cr.shape[0]) // 2 * 2, H_OUT))
        cv2.putText(cr, c, (8, 22), 0, 0.7, (255, 255, 255), 2); tiles.append(cr)
    fr = np.hstack(tiles)
    cv2.putText(fr, f'{take} f{f}  holder: {lab[int(hold[f])]}  IoU {B["iou"][f].round(2)}', (8, H_OUT - 12), 0, 0.7, (255, 255, 255), 2)
    if ff is None:
        os.makedirs(os.path.dirname(outp), exist_ok=True)
        ff = subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{fr.shape[1]}x{fr.shape[0]}',
                               '-r', f'{float(B["fps"]):.3f}', '-i', '-', '-c:v', 'libx264', '-crf', '23', '-pix_fmt', 'yuv420p', outp], stdin=subprocess.PIPE)
    ff.stdin.write(fr.tobytes())
ff.stdin.close(); ff.wait(); print('wrote', outp)
