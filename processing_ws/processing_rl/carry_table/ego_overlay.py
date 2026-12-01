"""Overlay EgoHand SOMA-25 skeletons on ego frames of chosen takes. python ego_overlay.py <C|H> <out.jpg> take:frac ..."""
import os as _rlp_os  # portable paths: see paths.env.example
_RLP_ROOT = _rlp_os.environ.get('RLP_ROOT') or _rlp_os.path.normpath(_rlp_os.path.join(_rlp_os.path.dirname(_rlp_os.path.abspath(__file__)), '../../..'))
import numpy as np, cv2, json, sys
E = f'{_RLP_ROOT}/processing_ws/processing_rl'
sys.path.insert(0, f'{E}/handover'); from exo_time import exo_to_disp
W = f'{E}/carry_table/work'; T = json.load(open(f'{W}/takes.json')); tm = T['timing']
cam, outp = sys.argv[1], sys.argv[2]
k = json.load(open(f'{E}/egohand/intrinsics_EgoCam_{cam}_kb4.json'))
KM = np.array(k['camera_matrix']['matrix_3x3'], float); KD = np.array(k['distortion_coefficients'], float).reshape(4, 1)
cap = cv2.VideoCapture(f'{E}/carry_table/raw/EgoCam_{cam}.MP4')
R = {s: np.load(f'{E}/egohand/carry_table/out/EgoCam_{cam}/{s}_results.npz', allow_pickle=True) for s in ('left', 'right')}
idx = {s: {int(f): i for i, f in enumerate(R[s]['frame_names'])} for s in R}
BONES = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8, 9], [0, 10, 11, 12, 13, 14], [0, 15, 16, 17, 18, 19], [0, 20, 21, 22, 23, 24]]
COL = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 0, 255)]   # thumb red, index green, middle blue, ring yellow, little magenta
tiles = []
for spec in sys.argv[3:]:
    tk, fr = spec.split(':'); t = [x for x in T['takes'] if x['name'] == tk][0]; f = int(t['exo_start'] + float(fr) * t['n_frames'])
    e = int(round((exo_to_disp(tm['exo'], f) - tm[f'EgoCam_{cam}']['offset']) * tm[f'EgoCam_{cam}']['fps']))
    cap.set(1, e); ok, im = cap.read()
    for s in R:
        if e not in idx[s]: continue
        i = idx[s][e]; X = (R[s]['joints'][i] + R[s]['cam_t'][i]).reshape(-1, 1, 3).astype(np.float64)
        uv, _ = cv2.fisheye.projectPoints(X, np.zeros(3), np.zeros(3), KM, KD); uv = uv.reshape(-1, 2)
        for b, cl in zip(BONES, COL):
            for a_, b_ in zip(b[:-1], b[1:]): cv2.line(im, tuple(uv[a_].astype(int)), tuple(uv[b_].astype(int)), cl, 4)
    cv2.putText(im, f'{cam} {spec}', (20, 60), 0, 2, (0, 0, 255), 4); tiles.append(cv2.resize(im, (960, 540)))
while len(tiles) % 2: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(outp, np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]))
