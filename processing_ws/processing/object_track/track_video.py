"""Ad-hoc: render box trajectory wireframes over all cams as one mp4 (H.264).
Usage: python track_video.py <traj npz> <videos dir> <calib yaml> <out.mp4>"""
import sys, os, subprocess, cv2, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'id_repair')); from repair_mask_ids import load_calib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from track_box import corners_local
tr, vdir, calib, out = sys.argv[1:5]; d = np.load(tr); T = d['T_world_obj']; cams = load_calib(calib); names = sorted(cams)
loc = corners_local(d['dims']); E = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count('1') == 1]
caps = {c: cv2.VideoCapture(f'{vdir}/{c}.mp4') for c in names}
ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '1920x360', '-r', '30', '-i', '-',
                       '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', out], stdin=subprocess.PIPE)
for f in range(len(T)):
    tiles = []
    for c in names:
        ok, im = caps[c].read()
        if not ok: im = np.zeros((720, 1280, 3), np.uint8)
        X = loc @ T[f, :3, :3].T + T[f, :3, 3]; u = ((X - cams[c]['C']) @ cams[c]['R']) @ cams[c]['K'].T; u = (u[:, :2] / u[:, 2:]).astype(int)
        for i, j in E: cv2.line(im, tuple(u[i]), tuple(u[j]), (0, 255, 0), 3)
        lab = f'{c} f{f}' + (f' iou {d["iou"][f, names.index(c)]:.2f}' if 'iou' in d else '') + ('  REST' if 'rest' in d and d['rest'][f] else '')
        cv2.putText(im, lab, (15, 50), 0, 1.5, (255, 255, 255), 3); tiles.append(cv2.resize(im, (640, 360)))
    ff.stdin.write(np.hstack(tiles).tobytes())
ff.stdin.close(); ff.wait(); print('wrote', out)
