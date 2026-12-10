"""Mark task-goal clips' goal phase (frames >= the handover start, from variants.json events): from there the policy's goal
frames show the planned object path to the goal (supermimic/motion.py goal_phase).  python tools/add_goal_phase.py <dir> [...]"""
import sys, glob, json, numpy as np
for D in sys.argv[1:]:
  h0 = json.load(open(f'{D}/variants.json'))['events']['handover'][0]
  for f in glob.glob(f'{D}/a*/*.npz'):
    d = dict(np.load(f, allow_pickle=True)); d['goal_phase'] = np.arange(len(d['box_pos_w'])) >= h0; np.savez(f, **d)
  print(D, 'goal phase from frame', h0)
