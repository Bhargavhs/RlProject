"""Undistort every camera of a hand_over_test-format session and cut it into synced takes.

Inputs: <raw>/cam_{1,2,3}.mp4 (+ .npz fisheye, calibrated at image_size, rescaled to the video),
        <raw>/EgoCam_{C,H}.MP4 (+ ego_cam_{c,h}.json, Kannala-Brandt = OpenCV fisheye), and
        takes.json from segment_takes.py.
Master timeline = exo frame index (cam_1..3 are frame-locked). Exo frames are copied 1:1; each ego
output frame is the ego frame nearest in display time (display = s*f_exo + o; ego t = display - offset).
Output: <out>/take_XX/<cam>.mp4 written at the exo true mean rate (~23.78 fps);
        <out>/intrinsics_<cam>.json (new pinhole K per camera).
Exo -> 1920x1080 pinhole with the npz K rescaled 1280x720 -> 1920x1080 (x1.5); ego -> 1920x1080 pinhole
(new K = balance-0 estimate).
Usage: python undistort_split.py <raw_dir> <takes.json> <out_dir> [cam ...]
  (default cams: cam_1..3 + the EgoCam_{C,H,L,R} found in raw_dir and timing; pass a takes json with only some takes
  to cut just those)
"""
import json, subprocess, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from exo_time import exo_to_disp

raw, takes_f, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
T = json.load(open(takes_f)); TM = T['timing']; EX = TM['exo']
OUT_FPS = EX['real_fps']
FILES = dict(cam_1='cam_1.mp4', cam_2='cam_2.mp4', cam_3='cam_3.mp4', EgoCam_C='EgoCam_C.MP4', EgoCam_H='EgoCam_H.MP4',
             EgoCam_L='EgoCam_L.MP4', EgoCam_R='EgoCam_R.MP4')  # L / R: 4-agent sessions (carry_table_4_agent_test)
# default: the exo cams + every ego camera present in <raw> AND in the timing (2-agent sessions: C, H as before)
CAMS = sys.argv[4:] or [c for c in FILES if c.startswith('cam_') or ((raw / FILES[c]).exists() and c in TM)]
EXO_OUT, EGO_OUT = (1920, 1080), (1920, 1080)  # full video resolution


def calib(cam, W, H):
    if cam.startswith('cam_'):
        d = np.load(raw / f'{cam}.npz'); K = d['K'].copy(); D = d['D'].reshape(4)
        sx, sy = W / d['image_size'][0], H / d['image_size'][1]; size = EXO_OUT
    else:
        j = json.load(open(raw / f'ego_cam_{cam[-1].lower()}.json')); K = np.array(j['K']); D = np.array(j['D'])
        sx, sy = W / j['image_size'][0], H / j['image_size'][1]; size = EGO_OUT
    K[0] *= sx; K[1] *= sy  # rescale calibration to the actual video resolution
    if cam.startswith('cam_'): Knew = K.copy()  # exo distortion is mild: keep the native (rescaled) K, full res
    else: Knew = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K, D, (W, H), np.eye(3), balance=0.0, new_size=size)
    m1, m2 = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), Knew, size, cv2.CV_16SC2)
    return m1, m2, Knew, size


def writer(path, size):
    path.parent.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{size[0]}x{size[1]}',
                             '-r', f'{OUT_FPS:.4f}', '-i', '-', '-c:v', 'libx264', '-crf', '17', '-preset', 'fast',
                             '-pix_fmt', 'yuv420p', str(path)], stdin=subprocess.PIPE)


out.mkdir(parents=True, exist_ok=True)
for cam in CAMS:
    cap = cv2.VideoCapture(str(raw / FILES[cam]))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    m1, m2, Knew, size = calib(cam, W, H)
    jobs = []
    for tk in T['takes']:
        f = np.arange(tk['exo_start'], tk['exo_end'])
        src = f if cam.startswith('cam_') else \
            np.round((exo_to_disp(EX, f) - TM[cam]['offset']) * TM[cam]['fps']).astype(int)
        if src.min() < 0 or src.max() >= n_src:
            print(f'WARNING {cam} {tk["name"]}: outside recording, clamping', src.min(), src.max(), n_src)
            src = np.clip(src, 0, n_src - 1)
        jobs.append((tk['name'], src))
    need = {}
    for name, src in jobs:
        for s in src: need.setdefault(int(s), []).append(name)
    procs = {name: writer(out / name / f'{cam}.mp4', size) for name, _ in jobs}
    pending = {name: len(src) for name, src in jobs}
    black = np.zeros((size[1], size[0], 3), np.uint8)
    f, last = 0, max(need)
    while f <= last:  # decode sequentially: frame seeking in HEVC/mpeg4 is not frame-accurate
        ok = cap.grab()
        if f in need:
            ok, img = cap.retrieve() if ok else (False, None)
            und = cv2.remap(img, m1, m2, cv2.INTER_LINEAR) if ok else black
            for name in need[f]:  # repeated src frames (ego nearest-neighbour) are written repeatedly
                procs[name].stdin.write(und.tobytes()); pending[name] -= 1
                if pending[name] == 0: procs[name].stdin.close(); procs[name].wait()
        f += 1
    json.dump(dict(K=Knew.tolist(), resolution=list(size), model='pinhole', source=FILES[cam], fps=OUT_FPS), open(out / f'intrinsics_{cam}.json', 'w'), indent=2)
    print(cam, 'done', {n: len(s) for n, s in jobs}, flush=True)
