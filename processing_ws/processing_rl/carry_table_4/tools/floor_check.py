"""Checklist section 3 floor check on exported takes: lowest-foot plane (lower envelope) over all people and frames,
per take and pooled; per-person lowest-foot height stats. python floor_check.py <export dir> take_29 take_30 ..."""
import sys, numpy as np
SOLE = np.array([60, 62, 63, 65])


def fit(F):
    keep = np.ones(len(F), bool)
    for _ in range(4):
        c = np.linalg.lstsq(np.c_[F[keep, :2], np.ones(keep.sum())], F[keep, 2], rcond=None)[0]
        r = F[:, 2] - np.c_[F[:, :2], np.ones(len(F))] @ c; keep = r < np.percentile(r, 40)
    return c, r, keep


allF = []
for tk in sys.argv[2:]:
    E = np.load(f'{sys.argv[1]}/{tk}.npz'); J = E['joints']; names = E['actor_names']
    Fs = [J[a][np.arange(J.shape[1]), SOLE[np.argmin(J[a][:, SOLE, 2], -1)]] for a in range(len(J))]
    F = np.concatenate(Fs); allF.append(F); c, r, keep = fit(F)
    ext = np.ptp(F[:, :2], 0)
    print(f'{tk}: dz/dx {c[0]:+.4f} dz/dy {c[1]:+.4f} -> {np.degrees(np.arctan(np.hypot(c[0], c[1]))):.2f} deg, offset {c[2]*100:+.1f} cm, '
          f'residual {r[keep].std()*100:.1f} cm, foot xy extent {ext[0]:.2f} x {ext[1]:.2f} m')
    print('   lowest foot z per person p5/p50 (cm): ' + ', '.join(f'{n} {np.percentile(f[:, 2], 5)*100:+.1f}/{np.median(f[:, 2])*100:+.1f}' for n, f in zip(names, Fs)))
F = np.concatenate(allF); c, r, keep = fit(F)
print(f'POOLED: dz/dx {c[0]:+.4f} dz/dy {c[1]:+.4f} -> {np.degrees(np.arctan(np.hypot(c[0], c[1]))):.2f} deg, offset {c[2]*100:+.1f} cm, residual {r[keep].std()*100:.1f} cm')
