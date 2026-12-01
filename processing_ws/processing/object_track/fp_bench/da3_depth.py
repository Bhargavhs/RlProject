"""Ad-hoc: per-frame monocular metric depth with DA3METRIC-LARGE (run in the `da3` env).
metric_depth = focal_px(at processed res) * net_output / 300  (per DA3 README).
Usage: python da3_depth.py <videos dir> <calib yaml> <out dir> [process_res=504]
Saves <out>/<cam>_depth.npy (N,h,w float16, metres, at processed resolution)."""
import sys, os, warnings, cv2, numpy as np, torch, yaml
warnings.filterwarnings('ignore')
from depth_anything_3.api import DepthAnything3
vdir, calib, out = sys.argv[1:4]; pres = int(sys.argv[4]) if len(sys.argv) > 4 else 504
os.makedirs(out, exist_ok=True)
cams = yaml.safe_load(open(calib))['cameras']
model = DepthAnything3.from_pretrained('depth-anything/DA3METRIC-LARGE').to('cuda').eval()
for c in sorted(cams):
    fx, fy = cams[c]['intrinsics'][:2]; cap = cv2.VideoCapture(f'{vdir}/{c}.mp4'); D = []
    while True:
        ok, im = cap.read()
        if not ok: break
        with torch.inference_mode():
            p = model.inference([cv2.cvtColor(im, cv2.COLOR_BGR2RGB)], process_res=pres)
        d = p.depth[0]; h, w = d.shape
        D.append((0.5 * (fx + fy) * (w / 1280.0) * d / 300.0).astype(np.float16))
    D = np.stack(D); np.save(f'{out}/{c}_depth.npy', D); print(c, D.shape, 'median depth', float(np.median(D)))
