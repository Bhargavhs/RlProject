"""Like qc_take_sheet.py but over all 5 takes, on frames matching a condition: 'confL' (hand_conf L > 0.5), 'confR', 'partL' (partner L > 0.5), 'partR'.
python qc_select_sheet.py <cam> <clip A> <kb4> <cond> <out> [n=8]"""
import sys, subprocess, numpy as np, glob, tempfile, os, cv2
cam, A, kb4, cond, out = sys.argv[1:6]; n = int(sys.argv[6]) if len(sys.argv) > 6 else 8
h = 0 if cond.endswith('L') else 1
rows = []
for f in sorted(glob.glob(f'takes/take_*/hand_EgoCam_{cam}.npz')):
    d = np.load(f); m = (d['hand_conf'][:, h] > 0.5) if cond.startswith('conf') else (d['partner'][:, h] > 0.5)
    rows += [(f, i) for i in np.where(m)[0]]
sel = [rows[i] for i in np.linspace(0, len(rows) - 1, min(n, len(rows))).astype(int)]
tiles = []
for f, i in sel:
    d = dict(np.load(f)); N = len(d['exo_frames']); tmp = tempfile.mktemp(suffix='.npz')
    sub = {k: (v[i:i + 1] if hasattr(v, 'shape') and v.ndim and len(v) == N else v) for k, v in d.items()}
    np.savez(tmp, **sub); tj = tempfile.mktemp(suffix='.jpg')
    subprocess.run(['python3', os.path.join(os.path.dirname(__file__), 'qc_take_sheet.py'), tmp, f'clips/EgoCam_{cam}_t29_33.mp4', kb4, A, tj, '1'], check=True, capture_output=True)
    t = cv2.imread(tj)[:432, :768]; cv2.putText(t, f.split('/')[1], (10, 425), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2); tiles.append(t)
while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(out, np.vstack([np.hstack(tiles[j:j + 4]) for j in range(0, len(tiles), 4)]), [cv2.IMWRITE_JPEG_QUALITY, 85]); print('wrote', out, len(rows), 'matching')
