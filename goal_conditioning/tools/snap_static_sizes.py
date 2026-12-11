"""Multi-take training needs one size per static box slot (supermimic/multi.py): copy a reference take's half-extents into
every clip; the per-take scan fits differ by < 0.5 mm (table legs / braces). Positions and orientations are untouched.
  python tools/snap_static_sizes.py <ref_clip.npz> <dir> [...]"""
import sys, glob, numpy as np
ref = np.load(sys.argv[1])['static_boxes']
for D in sys.argv[2:]:
  dmax = 0.0; n = 0
  for f in glob.glob(f'{D}/a*/*.npz'):
    d = dict(np.load(f, allow_pickle=True)); s = d['static_boxes']; assert s.shape == ref.shape, f
    dmax = max(dmax, float(np.abs(s[:, 7:10] - ref[:, 7:10]).max())); s = s.copy(); s[:, 7:10] = ref[:, 7:10]; d['static_boxes'] = s
    np.savez(f, **d); n += 1
  print(D, n, 'clips, largest size change %.2f mm' % (dmax * 1000)); assert dmax < 1e-3
