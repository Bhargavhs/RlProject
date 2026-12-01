"""Export one RL_Project take: smoothed SMPL-X for both actors, labelled C / H, one npz.

World: Z-up metres, floor z=0 (fit_floor.py on top of extrinsics.json, cam_1-relative AprilTag calib).
fps = the exo cameras' true mean rate (~23.78; the mp4s are stamped 30). Smoothing and SMPL-X recompute are
the same as processing/export/export_take.py (Hampel + Savitzky-Golay; locked-head neutral, 16 betas).
Actor identity: each take ends with actor C raising a hand to cover their ego camera, so the actor whose
wrist gets closest to their own head in the last --tail_s seconds is C.
Usage: python export_take_rl.py <take_XX> [--ds rl_hand_over_test] [--tag rl] [--out_dir D] [--no_smooth]
N people (2026-11-28, carry_table_4_agent_test): --n_people N (default 2). With N != 2 (or --neutral_ids) the actors are
  exported as body_0..body_{N-1} without C/H naming or cover check; export slot i is matched to slot i of --ref_take
  (Hungarian on body shape + role in the group, see match_to_ref) so body ids are consistent across takes. Extra keys:
  mamma_body_ids (N,) MaMMA body id per export slot, match_cost (N,N) cost[slot_ref, mamma_body], match_info (json str),
  n_views (N,T) exo cams with >= 50 visible ma_2d landmarks of that body (< 2: monocular, depth/pose unreliable), mamma_tag.
Output keys: fps, world, actor_names ['C', 'H'], smplx_pose (2,N,165), smplx_betas (2,16), smplx_transl (2,N,3),
  joints (2,N,127,3), exo_frames (N,) exo frame index in the raw session, display_time_s (N,) BitCode time,
  cover_wrist_head_dist_m (2,), smplx_model, smoothed
"""
import os as _rlp_os  # portable paths: see paths.env.example
_RLP_ROOT = _rlp_os.environ.get('RLP_ROOT') or _rlp_os.path.normpath(_rlp_os.path.join(_rlp_os.path.dirname(_rlp_os.path.abspath(__file__)), '../../..'))
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, f'{_RLP_ROOT}/processing_ws/processing/export')
from export_take import M, smooth_rotations, smooth_translation  # noqa: E402
sys.path.insert(0, f'{M}/optimization')
from utils_smplx import get_smplx_models, get_smplx_forward  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exo_time import exo_to_disp  # noqa: E402

H = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('take'); ap.add_argument('--ds', default='rl_hand_over_test'); ap.add_argument('--tag', default='rl')
ap.add_argument('--out_dir', default=f'{H}/../export/hand_over_test'); ap.add_argument('--no_smooth', action='store_true')
ap.add_argument('--takes_json', default=f'{H}/work/takes.json'); ap.add_argument('--tail_s', type=float, default=1.5)
ap.add_argument('--c_body', type=int, default=None, help='force C = this MaMMA body id (identity checked by eye, e.g. clothing vs the ego views)')
ap.add_argument('--ref_take', default='take_01', help='already-exported take whose C/H labels are trusted')
ap.add_argument('--n_people', type=int, default=2)
ap.add_argument('--neutral_ids', action='store_true', help='body_0.. names, no C/H (implied by --n_people != 2)')
ap.add_argument('--order', default=None, help='force export order, comma-separated MaMMA body ids (checked by eye)')
a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
NP = a.n_people; NEUTRAL = a.neutral_ids or NP != 2
T = json.load(open(a.takes_json)); tk = next(t for t in T['takes'] if t['name'] == a.take); EX = T['timing']['exo']
fps = tk.get('fps', EX['real_fps'])  # per-take mean rate (piecewise exo timing) when segment_takes wrote it
d3 = f'{M}/output/ma_3d/{a.tag}/{a.ds}/{a.take}'
prm = [np.load(f'{d3}/smplx_params_body_id-{b:02d}.npz', allow_pickle=True) for b in range(NP)]
ref = [np.load(f'{d3}/verts_joints_body_id-{b:02d}.npz')['pred_joints'] for b in range(NP)]
N = prm[0]['smplx_pose'].shape[0]
assert N == tk['n_frames'], (N, tk['n_frames'])
models = get_smplx_models(f'{M}/data/body_models/smplx_locked_head', 16, n_people=1, device='cuda')[0]


def fwd(pose, be, tr):
    with torch.no_grad():
        f = lambda x: torch.tensor(x, dtype=torch.float32, device='cuda')
        return get_smplx_forward(f(pose), f(np.tile(be, (len(pose), 1))), f(tr), 'neutral', models).joints.cpu().numpy()


poses, transl, betas, joints = [], [], [], []
for b in range(NP):
    pose = prm[b]['smplx_pose'].astype(np.float64); tr = prm[b]['smplx_translation'].astype(np.float64); be = prm[b]['smplx_betas'][0]
    err = np.abs(fwd(pose, be, tr) - ref[b]).max()
    assert err < 1e-3, f'SMPL-X reconstruction mismatch ({err:.4f} m)'
    if not a.no_smooth: pose = smooth_rotations(pose); tr = smooth_translation(tr)
    J = fwd(pose, be, tr)
    jr = np.linalg.norm(np.diff(ref[b][:, 0], axis=0), axis=1); js = np.linalg.norm(np.diff(J[:, 0], axis=0), axis=1)
    print(f'body {b}: pelvis jump max {jr.max() * 100:.1f} -> {js.max() * 100:.1f} cm | foot z p5 {np.percentile(J[:, [7, 8, 10, 11], 2].min(1), 5):+.3f} m '
          f'| height {(J[:, 15, 2] - J[:, [10, 11], 2].min(1)).max():.2f} m (head joint - toes)')
    poses.append(pose.astype(np.float32)); transl.append(tr.astype(np.float32)); betas.append(be.astype(np.float32)); joints.append(J.astype(np.float32))



def group_frame_xy(J, n0=None):
    """Pelvis xy over the first n0 frames (default 1 s), expressed in the group frame: origin = group centroid,
    x = major principal axis of the people's positions. Returns (P, R) P: (people, 2)."""
    n0 = n0 or max(1, int(round(fps)))
    P = J[:, :n0, 0, :2].mean(1); P = P - P.mean(0)
    w, V = np.linalg.eigh(P.T @ P); ax = V[:, np.argmax(w)]
    R = np.array([ax, [-ax[1], ax[0]]]); return P @ R.T


def match_to_ref(B_, J_, Rb, RJ):
    """Hungarian match of this take's bodies to the reference take's export slots.
    cost[i, b] = |betas_b - betas_ref_i| / 3 + |role_b - role_ref_i| / 0.3, role = start position in the group frame;
    the group frame's axis sign is ambiguous (the table gets turned / carried back), so the best of the 4 sign flips
    is used. Returns order (ref slot -> body), cost matrix, info."""
    from scipy.optimize import linear_sum_assignment
    cb = np.linalg.norm(B_[None] - Rb[:, None], axis=-1) / 3
    G, Gr = group_frame_xy(J_), group_frame_xy(RJ)
    best = None
    for sx in (1, -1):
        for sy in (1, -1):
            cr = np.linalg.norm(G[None] * [sx, sy] - Gr[:, None], axis=-1) / 0.3
            C = cb + cr; ri, ci = linear_sum_assignment(C); tot = C[ri, ci].sum()
            if best is None or tot < best[0]: best = (tot, ci, C, (sx, sy), cr)
    tot, ci, C, flip, cr = best
    ob = linear_sum_assignment(cb)[1]
    info = dict(total_cost=float(tot), flip=flip, betas_only_order=ob.tolist(), betas_only_agrees=bool((ob == ci).all()),
                betas_cost=np.round(cb, 2).tolist(), role_cost=np.round(cr, 2).tolist())
    return ci, C, info


if NEUTRAL:
    B_, J_ = np.stack(betas), np.stack(joints)
    ref_f = f'{a.out_dir}/{a.ref_take}.npz'; mcost = np.zeros((NP, NP)); info = {}
    if a.take != a.ref_take and os.path.exists(ref_f):
        R = np.load(ref_f)
        order, mcost, info = match_to_ref(B_, J_, R['smplx_betas'], R['joints'])
        order = [int(x) for x in order]
        print(f'identity vs {a.ref_take}: order (ref slot -> MaMMA body) {order}, total cost {info["total_cost"]:.2f}, '
              f'flip {info["flip"]}, betas-only order {info["betas_only_order"]}')
        print('cost[ref slot, body]:\n' + np.array2string(mcost, precision=2))
    else:
        order = list(range(NP)); print('reference take (or none exported yet): order = MaMMA body ids')
    if a.order: order = [int(x) for x in a.order.split(',')]; print(f'order forced to {order}'); info['forced'] = True
    f_exo = np.arange(tk['exo_start'], tk['exo_end'])
    d2 = f'{M}/output/ma_2d/{a.tag}/{a.ds}/{a.take}'   # views per body/frame: cams with >= 50 visible ma_2d landmarks
    nv = sum((np.load(f'{d2}/{c}')['visibilities'] > 0.5).sum(-1) >= 50 for c in sorted(os.listdir(d2)) if c.startswith('cam_') and c.endswith('.npz')).T
    for i, b in enumerate(order):
        print(f'body_{i} (MaMMA {b}): frames seen by <2 cams {int((nv[b] < 2).sum())}/{N}')
    out = f'{a.out_dir}/{a.take}.npz'
    np.savez(out, fps=fps, world='Z-up metres, floor z=0; extrinsics.json (cam_1-relative) + fit_floor.py / leveled T_world_ref',
             n_views=nv[order].astype(np.int8), mamma_tag=a.tag,
             actor_names=np.array([f'body_{i}' for i in range(NP)]), smplx_pose=np.stack(poses)[order],
             smplx_betas=np.stack(betas)[order], smplx_transl=np.stack(transl)[order], joints=J_[order],
             exo_frames=f_exo, display_time_s=exo_to_disp(EX, f_exo), mamma_body_ids=np.array(order),
             match_cost=mcost, match_info=json.dumps(info),
             smplx_model='SMPL-X locked-head neutral, 16 betas, flat_hand_mean=False, use_pca=False', smoothed=not a.no_smooth)
    print('wrote', out); sys.exit(0)

# C = actor whose wrist (SMPL-X joints 20/21) comes closest to their head (15) at the end of the take
tail = slice(max(0, N - int(a.tail_s * fps)), N)
dist = np.array([np.linalg.norm(joints[b][tail][:, [20, 21]] - joints[b][tail][:, [15]], axis=-1).min() for b in (0, 1)])
c = int(np.argmin(dist))
print(f'cover check: wrist-head min dist body0 {dist[0]:.2f} m, body1 {dist[1]:.2f} m -> C = body {c}')
# Primary identity cue (cover gestures get cut by the take boundary): consistency with the reference take's
# actors in body shape (betas) and standing position (mean pelvis xy). Cover check is the fallback/diagnostic.
ref_f = f'{a.out_dir}/{a.ref_take}.npz'
if a.take != a.ref_take and os.path.exists(ref_f):
    R = np.load(ref_f); Rb, Rxy = R['smplx_betas'], R['joints'][:, :, 0, :2].mean(1)
    B_, XY = np.stack(betas), np.stack([j[:, 0, :2].mean(0) for j in joints])
    cost = lambda o: sum(np.linalg.norm(B_[o[i]] - Rb[i]) / 3 + np.linalg.norm(XY[o[i]] - Rxy[i]) / 0.3 for i in (0, 1))
    k_same, k_swap = cost([0, 1]), cost([1, 0])
    c_ref = 0 if k_same < k_swap else 1
    print(f'identity vs {a.ref_take}: cost C=body0 {k_same:.1f}, C=body1 {k_swap:.1f} -> C = body {c_ref}'
          + ('' if c_ref == c else f'   (overrides cover check)'))
    c = c_ref
if a.c_body is not None: print(f'C forced to body {a.c_body}'); c = a.c_body
order = [c, 1 - c]
f_exo = np.arange(tk['exo_start'], tk['exo_end'])
out = f'{a.out_dir}/{a.take}.npz'
np.savez(out, fps=fps, world='Z-up metres, floor z=0; extrinsics.json (cam_1-relative) + fit_floor.py',
         actor_names=np.array(['C', 'H']), smplx_pose=np.stack(poses)[order], smplx_betas=np.stack(betas)[order],
         smplx_transl=np.stack(transl)[order], joints=np.stack(joints)[order],
         exo_frames=f_exo, display_time_s=exo_to_disp(EX, f_exo), cover_wrist_head_dist_m=dist[order],
         smplx_model='SMPL-X locked-head neutral, 16 betas, flat_hand_mean=False, use_pca=False', smoothed=not a.no_smooth)
print('wrote', out)
