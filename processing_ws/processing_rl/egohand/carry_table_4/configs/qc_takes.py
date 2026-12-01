"""QC table over takes/take_XX/hand_EgoCam_X.npz.
Per cam / take: fraction of exo frames with a confident (hand_conf > 0.5) own L / R hand / both, overall and in the
'lifted' window (estimated as the middle 50% of the take: no table track yet), partner-flagged frames (partner > 0.5),
and the L/R side check: on frames where both hands are confident, fraction with the left wrist left of the right wrist
in the upright camera view (camera-frame x; R's keypoints are in the raw = upside-down frame, so x is negated).
python qc_takes.py <takes_dir>
"""
import glob, os, sys
import numpy as np

root = sys.argv[1]
rows = []
print(f"{'cam':4s} {'take':8s} {'N':>4s} | {'L':>5s} {'R':>5s} {'both':>5s} | lift {'L':>5s} {'R':>5s} {'both':>5s} | partner L/R | L-left-of-R")
for f in sorted(glob.glob(f'{root}/take_*/hand_EgoCam_*.npz'), key=lambda p: (p.split('_')[-1], p)):
    d = np.load(f); t = os.path.basename(os.path.dirname(f)); cam = f.split('EgoCam_')[-1][:-4]
    C = d['hand_conf'] > 0.5; N = len(C); lo, hi = N // 4, N - N // 4
    P = (d['partner'] > 0.5).sum(0)
    kp = d['hand_kp_cam']; sgn = -1 if ('rot180' in d.files and d['rot180']) else 1
    both = C.all(1)
    side = np.mean(sgn * kp[both, 0, 0, 0] < sgn * kp[both, 1, 0, 0]) if both.any() else np.nan
    print(f"{cam:4s} {t:8s} {N:4d} | {C[:, 0].mean():5.2f} {C[:, 1].mean():5.2f} {both.mean():5.2f} | "
          f"     {C[lo:hi, 0].mean():5.2f} {C[lo:hi, 1].mean():5.2f} {both[lo:hi].mean():5.2f} | {P[0]:4d} {P[1]:4d}  | {side:5.2f} (n={both.sum()})")
