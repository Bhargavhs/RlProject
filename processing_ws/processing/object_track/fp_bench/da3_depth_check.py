"""Ad-hoc: how accurate / temporally stable is DA3 metric depth vs known geometry?
Reference depth: floor plane z=0 (open capture area, people/box masked out) and the tracked box cuboid.
Usage: python da3_depth_check.py <da3 dir> <calib> <box traj npz> <box mask dir> <actor mask dir>"""
import sys, os, glob, cv2, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'id_repair')); from repair_mask_ids import load_calib
dd, calib, tr, bm, am = sys.argv[1:6]; cams = load_calib(calib); tj = np.load(tr); T = tj['T_world_obj']; half = np.array(tj['dims']) / 2
for c in sorted(cams):
    D = np.load(f'{dd}/{c}_depth.npy').astype(np.float32); n, h, w = D.shape; cam = cams[c]
    K = cam['K'].copy(); K[0] *= w / 1280; K[1] *= h / 720
    uu, vv = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    dirs = np.stack([uu, vv, np.ones_like(uu)], -1) @ np.linalg.inv(K).T      # camera-frame rays with z=1
    dw = dirs @ cam['R'].T                                                     # world-frame (unnormalised, cam z=1)
    s = -cam['C'][2] / dw[..., 2]                                              # floor hit: depth (cam z) = s
    P = cam['C'] + s[..., None] * dw
    floor = (s > 0) & (np.abs(P[..., 0]) < 2.5) & (np.abs(P[..., 1]) < 2.5)
    rf, rb, eb = [], [], []
    for f in range(n):
        occ = np.zeros((720, 1280), np.uint8)
        for p in glob.glob(f'{am}/{c}/masks/mask_{f:04d}_*.png'): occ |= (cv2.imread(p, 0) > 0).astype(np.uint8)
        box = cv2.imread(f'{bm}/{c}/{f:04d}.png', 0) > 0
        occ = cv2.resize(cv2.dilate(occ | box.astype(np.uint8), np.ones((25, 25), np.uint8)), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        m = floor & ~occ
        if m.sum() > 200: rf.append(np.median(D[f][m] / s[m]))
        # box: ray/oriented-box slab intersection on visible box pixels
        bx = cv2.resize(box.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        if bx.sum() > 30:
            R, t = T[f, :3, :3], T[f, :3, 3]; o = (cam['C'] - t) @ R; d = dw[bx] @ R
            with np.errstate(divide='ignore', invalid='ignore'):
                t1 = (-half - o) / d; t2 = (half - o) / d
            tn = np.nanmax(np.minimum(t1, t2), 1); tf = np.nanmin(np.maximum(t1, t2), 1); hit = (tn <= tf) & (tn > 0)
            if hit.sum() > 20:
                ref = tn[hit]; pred = D[f][bx][hit]; rb.append(np.median(pred / ref)); eb.append(np.median(np.abs(pred - ref)))
    rf, rb, eb = map(np.array, (rf, rb, eb))
    print(f'{c}: FLOOR scale DA3/true median {np.median(rf):.3f}, temporal std {rf.std():.3f}, range {rf.min():.2f}-{rf.max():.2f}, '
          f'frame-to-frame |d scale| p95 {np.percentile(np.abs(np.diff(rf)), 95):.3f} | '
          f'BOX scale median {np.median(rb):.3f}, std {rb.std():.3f}, abs err median {np.median(eb)*100:.0f} cm p90 {np.percentile(eb, 90)*100:.0f} cm, '
          f'frame-to-frame |d scale| p95 {np.percentile(np.abs(np.diff(rb)), 95):.3f}')
