"""Fully automatic multi-view identity repair for MaMMA ma_masks output.

MaMMA's ma_masks tracks identities per camera with SAM2 and only matches across
cameras at init; in-camera ID swaps / duplicate tracks are never corrected. With
our metric, calibrated rig we can instead track the actors in 3D:

  1. Per camera & frame, load every SAM mask, drop tiny ones, and de-duplicate
     masks that cover the same person (high IoU / containment).
  2. Each surviving mask -> a 3D viewing ray through its centroid.
  3. Initialise N actor tracks at the frame/assignment with the lowest multi-view
     triangulation residual (people must stand inside the capture area).
  4. Propagate forward and backward: per camera, Hungarian-assign masks to tracks
     by point-to-ray distance; re-triangulate each track from its assigned rays.
     Assignments that are ambiguous (both tracks near the same ray, i.e. an
     occlusion) or far from every track (bystanders) are not written.
  5. Write masks/mask_{frame:04d}_{track+1:02d}.png with globally consistent IDs.

Usage:
  python repair_mask_ids.py --masks_in <ma_masks/.../take_XX> --masks_out <dir>
                            --calib <mamma calib yaml> [--n_people 2] [--area_xy 4.0]
  --n_people > 2 (2026-11-28, carry_table_4_agent_test): tuple-triangulation init + per-pair ambiguity test
  (the 2-person path is unchanged).
"""
import argparse, glob, json, os, re, shutil, itertools
import cv2, numpy as np, yaml
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation as Rot

MIN_AREA = 1500          # px; smaller masks are noise
DUP_IOU, DUP_CONTAIN = 0.5, 0.8
GATE_M = 0.45            # max point-to-ray distance (m) to accept an assignment
AMBIG_M = 0.10           # if swapping two assignments costs < this, the cam/frame is ambiguous
AREA_XY, Z_RANGE = 4.0, (0.3, 1.6)
APP_OK, APP_MARGIN = 0.25, 0.15   # appearance pass: accept a far instance (lost track) if this close / this much closer than to other tracks   # capture area half-extent (m) and torso-centroid height range


def load_calib(path):
    cams = {}
    for name, c in yaml.safe_load(open(path))['cameras'].items():
        fx, fy, cx, cy = c['intrinsics']; w, x, y, z = c['rotation_quaternion']
        cams[name] = dict(K=np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]]),
                          R=Rot.from_quat([x, y, z, w]).as_matrix(), C=np.array(c['translation'], float))
    return cams


def ray(cam, uv):
    d = cam['R'] @ np.linalg.solve(cam['K'], np.array([uv[0], uv[1], 1.0]))
    return cam['C'], d / np.linalg.norm(d)


def pt_ray_dist(p, r):
    o, d = r; v = p - o
    return np.linalg.norm(v - (v @ d) * d)


def triangulate(rays):
    A = np.zeros((3, 3)); b = np.zeros(3)
    for o, d in rays:
        P = np.eye(3) - np.outer(d, d); A += P; b += P @ o
    return np.linalg.lstsq(A, b, rcond=None)[0]


def plausible(p):
    return abs(p[0]) < AREA_XY and abs(p[1]) < AREA_XY and Z_RANGE[0] < p[2] < Z_RANGE[1]


def load_instances(cam_dir, n_frames):
    """{frame: [dict(mask_path, area, centroid, src_id)]} after de-duplication."""
    files = glob.glob(f'{cam_dir}/masks/mask_*_*.png'); per = {}
    for p in files:
        f, i = map(int, re.search(r'mask_(\d+)_(\d+)\.png$', p).groups()); per.setdefault(f, []).append((i, p))
    out = {}
    for f in range(n_frames):
        inst = []
        for i, p in sorted(per.get(f, [])):
            m = cv2.imread(p, 0) > 0; a = int(m.sum())
            if a < MIN_AREA: continue
            ys, xs = np.nonzero(m); inst.append(dict(src_id=i, path=p, mask=m, area=a, uv=(xs.mean(), ys.mean())))
        # de-duplicate: keep the larger of overlapping masks
        inst.sort(key=lambda d: -d['area']); keep = []
        for d in inst:
            dup = False
            for k in keep:
                inter = np.logical_and(d['mask'], k['mask']).sum()
                if inter / (d['area'] + k['area'] - inter) > DUP_IOU or inter / min(d['area'], k['area']) > DUP_CONTAIN:
                    dup = True; break
            if not dup: keep.append(d)
        for d in keep: d.pop('mask')
        out[f] = keep
    return out


def floor_xy(cam, d):
    """Floor point (z=0) under the lowest mask pixels (feet) of instance d; None if outside the capture area
    (feet hidden behind someone / the table -> the lowest pixel is not on the floor)."""
    m = cv2.imread(d['path'], 0) > 0; ys, xs = np.nonzero(m); yb = np.percentile(ys, 99.5)
    o, dd = ray(cam, (np.median(xs[ys >= yb - 15]), yb))
    if dd[2] >= -1e-3: return None
    p = (o - o[2] / dd[2] * dd)[:2]
    return p if abs(p[0]) < AREA_XY and abs(p[1]) < AREA_XY else None


def init_tracks_many(inst, cams, cam_names, n_people, n_frames, max_res=0.35, miss_pen=0.15, nofloor_pen=0.1):
    """N > 2 people: exhaustive permutations explode (P(n,4)^2 per frame). Instead triangulate every cross-camera
    instance tuple (one instance per camera, or none in at most one camera: with 4 people someone is often hidden in one
    view; such tuples pay miss_pen), keep plausible ones with mean point-to-ray residual < max_res, then pick n_people
    disjoint tuples with the lowest summed residual (branch and bound over the sorted tuples).
    Centroid rays of near-horizontal views nearly intersect for wrong pairs too, so the tuple cost adds the spread of the
    instances' floor points (feet ray hits z=0; nofloor_pen when hidden) around their mean."""
    best = None
    for f in range(0, n_frames, 3):
        per_cam = [inst[c][f] for c in cam_names]
        if sum(len(x) for x in per_cam) < 2 * n_people: continue
        R = [[ray(cams[c], d['uv']) for d in per_cam[ci]] for ci, c in enumerate(cam_names)]
        FL = [[floor_xy(cams[c], d) for d in per_cam[ci]] for ci, c in enumerate(cam_names)]
        cand = []
        for combo in itertools.product(*[[-1] + list(range(len(x))) for x in per_cam]):
            n_miss = sum(i < 0 for i in combo)
            if n_miss > 1 or len(cam_names) - n_miss < 2: continue
            rays = [R[ci][i] for ci, i in enumerate(combo) if i >= 0]
            p = triangulate(rays); r = np.mean([pt_ray_dist(p, q) for q in rays]) + miss_pen * n_miss
            fl = [FL[ci][i] for ci, i in enumerate(combo) if i >= 0]; ok = [q for q in fl if q is not None]
            r += nofloor_pen * (len(fl) - len(ok))
            if len(ok) >= 2: mu = np.mean(ok, 0); r += np.mean([np.linalg.norm(q - mu) for q in ok])
            if len(ok) >= 1 and np.linalg.norm(np.mean(ok, 0) - p[:2]) > 0.5: continue
            if r < max_res and plausible(p): cand.append((r, combo, p))
        cand.sort(key=lambda x: x[0])
        sol = [None]

        def dfs(start, chosen, cost):
            if len(chosen) == n_people:
                if sol[0] is None or cost < sol[0][0]: sol[0] = (cost, list(chosen))
                return
            for j in range(start, len(cand)):
                r, combo, p = cand[j]
                if sol[0] is not None and cost + r * (n_people - len(chosen)) >= sol[0][0]: break
                if any(any(combo[ci] >= 0 and combo[ci] == cand[k][1][ci] for ci in range(len(cam_names))) for k in chosen): continue
                if any(np.linalg.norm(p[:2] - cand[k][2][:2]) < 0.3 for k in chosen): continue
                chosen.append(j); dfs(j + 1, chosen, cost + r); chosen.pop()
        dfs(0, [], 0.0)
        if sol[0] is not None and (best is None or sol[0][0] < best[0]):
            best = (sol[0][0], f, [cand[k][2] for k in sol[0][1]])
    if best is None: raise RuntimeError('no frame with a plausible multi-view initialisation')
    return best


def init_tracks(inst, cams, cam_names, n_people, n_frames):
    """Search frames for the multi-view assignment with lowest triangulation residual."""
    if n_people > 2: return init_tracks_many(inst, cams, cam_names, n_people, n_frames)
    best = None
    for f in range(0, n_frames, 3):
        per_cam = [inst[c][f] for c in cam_names]
        if any(len(x) < n_people for x in per_cam): continue
        ref = cam_names[0]
        for ref_sel in itertools.combinations(range(len(per_cam[0])), n_people):
            choices = [[(ref_sel)]] + [list(itertools.permutations(range(len(x)), n_people)) for x in per_cam[1:]]
            for combo in itertools.product(*choices):
                pts, res = [], 0.0
                for k in range(n_people):
                    rays = [ray(cams[c], per_cam[ci][combo[ci][k]]['uv']) for ci, c in enumerate(cam_names)]
                    p = triangulate(rays); pts.append(p); res += np.mean([pt_ray_dist(p, r) for r in rays])
                if not all(plausible(p) for p in pts): continue
                if min(np.linalg.norm(a[:2] - b[:2]) for a, b in itertools.combinations(pts, 2)) < 0.3: continue
                if best is None or res < best[0]: best = (res, f, pts)
    if best is None: raise RuntimeError('no frame with a plausible multi-view initialisation')
    return best


def add_appearance(inst, videos, cam_names):
    """d['app']: sqrt of an L1-normalised HSV histogram (8x4x4 bins) of the mask's upper (15-50% of its height) and
    lower (55-95%) part, concatenated -> 0.5*|a-b|^2 is the squared Hellinger distance (per part, summed / 2)."""
    for c in cam_names:
        cap = cv2.VideoCapture(f'{videos}/{c}.mp4'); f = 0
        while f in inst[c]:
            ok, im = cap.read()
            if not ok: break
            hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
            for d in inst[c][f]:
                m = cv2.imread(d['path'], 0) > 0; ys = np.nonzero(m.any(1))[0]; y0, y1 = ys.min(), ys.max(); h = y1 - y0
                parts = []
                for a_, b_ in ((0.15, 0.5), (0.55, 0.95)):
                    mm = np.zeros_like(m); mm[int(y0 + a_ * h):int(y0 + b_ * h)] = True; mm &= m
                    hist = cv2.calcHist([hsv], [0, 1, 2], mm.astype(np.uint8), [8, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
                    parts.append(np.sqrt(hist / max(hist.sum(), 1)))
                d['app'] = np.concatenate(parts) / np.sqrt(2)
            f += 1


def app_models(assign_all, cam_names, n_people, f0, win):
    """Per-(cam, track) mean appearance over pass-1 assignments within +-win frames of the init frame (people still
    well separated there); a (cam, track) never seen there gets the track's mean over the other cams."""
    S = {}
    for f, asg in assign_all.items():
        if abs(f - f0) > win: continue
        for c in cam_names:
            for k, d in asg[c].items(): S.setdefault((c, k), []).append(d['app'])
    M = {key: np.mean(v, 0) for key, v in S.items() if len(v) >= 3}
    for k in range(n_people):
        allk = [M[(c, k)] for c in cam_names if (c, k) in M]
        for c in cam_names:
            if (c, k) not in M and allk: M[(c, k)] = np.mean(allk, 0)
    return M


def step(inst, cams, cam_names, f, tracks, n_people, app=None, w_app=0.0):
    """Assign instances at frame f to tracks; returns ({cam: {track: inst}}, new track positions).
    app: {(cam, track): appearance model}; adds w_app * Hellinger distance (m per unit) to the ray cost."""
    assign, rays_per = {}, {k: [] for k in range(n_people)}
    for c in cam_names:
        I = inst[c][f]; assign[c] = {}
        if not I: continue
        rays = [ray(cams[c], d['uv']) for d in I]
        cost = np.array([[pt_ray_dist(tracks[k], r) for r in rays] for k in range(n_people)])
        geo = cost.copy(); ad = np.full(cost.shape, np.inf)
        if app:
            for k in range(n_people):
                if (c, k) in app:
                    ad[k] = [np.linalg.norm(app[(c, k)] - d['app']) for d in I]; cost[k] += w_app * ad[k]
        rk, ci = linear_sum_assignment(cost)
        # ambiguity: if the best alternative assignment is almost as cheap, skip this camera
        if n_people == 2 and len(I) >= 2:
            alt = min(cost[0, a] + cost[1, b] for a, b in itertools.permutations(range(len(I)), 2) if (a, b) != (ci[0], ci[1]))
            if alt - cost[rk, ci].sum() < AMBIG_M: continue
        skip = set()
        if n_people > 2:   # N people: drop only the tracks involved in an ambiguous pair (swap or unused instance)
            asg = dict(zip(rk, ci)); unused = [i for i in range(len(I)) if i not in asg.values()]
            for k1, k2 in itertools.combinations(asg, 2):
                i1, i2 = asg[k1], asg[k2]
                if cost[k1, i2] + cost[k2, i1] - cost[k1, i1] - cost[k2, i2] < AMBIG_M: skip |= {k1, k2}
            for k1, i1 in asg.items():
                if any(cost[k1, u] - cost[k1, i1] < AMBIG_M for u in unused): skip.add(k1)
        for k, i in zip(rk, ci):
            if k in skip: continue
            # recovery of a lost track: far from the prediction but a clear appearance match
            app_ok = app and geo[k, i] < 2.0 and ad[k, i] < APP_OK and ad[k, i] + APP_MARGIN < np.delete(ad[:, i], k).min()
            if geo[k, i] < GATE_M or app_ok:
                assign[c][k] = I[i]; rays_per[k].append(rays[i])
    new = []
    for k in range(n_people):
        r = rays_per[k]
        if len(r) >= 2:
            p = triangulate(r); res = np.mean([pt_ray_dist(p, q) for q in r])
            jump_ok = np.linalg.norm(p - tracks[k]) < 0.5 or (app is not None and res < 0.1)
            new.append(p if plausible(p) and jump_ok else tracks[k])
        elif len(r) == 1:  # slide prediction onto the single ray
            o, d = r[0]; new.append(o + ((tracks[k] - o) @ d) * d)
        else:
            new.append(tracks[k])
    return assign, new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--masks_in', required=True); ap.add_argument('--masks_out', required=True)
    ap.add_argument('--calib', required=True); ap.add_argument('--n_people', type=int, default=2)
    ap.add_argument('--area_xy', type=float, default=AREA_XY, help='capture-area half extent (m) around the world origin')
    ap.add_argument('--videos', default=None, help='take videos dir: enables the appearance term (2nd tracking pass)')
    ap.add_argument('--w_app', type=float, default=0.5, help='m of ray distance per unit Hellinger distance')
    ap.add_argument('--app_win', type=int, default=25, help='appearance models from pass-1 frames within +-this of init')
    ap.add_argument('--app_ok', type=float, default=APP_OK); ap.add_argument('--app_margin', type=float, default=APP_MARGIN)
    a = ap.parse_args()
    globals()['APP_OK'], globals()['APP_MARGIN'] = a.app_ok, a.app_margin
    globals()['AREA_XY'] = a.area_xy
    cams = load_calib(a.calib)
    cam_names = sorted(d for d in os.listdir(a.masks_in) if d.startswith('cam_') and d in cams)
    n_frames = 1 + max(int(re.search(r'mask_(\d+)_', os.path.basename(p)).group(1))
                       for p in glob.glob(f'{a.masks_in}/{cam_names[0]}/masks/*.png'))
    inst = {c: load_instances(f'{a.masks_in}/{c}', n_frames) for c in cam_names}
    res, f0, tracks0 = init_tracks(inst, cams, cam_names, a.n_people, n_frames)
    print(f'init frame {f0}, residual {res:.3f} m, positions {np.round(tracks0, 2).tolist()}')

    def track(app=None):
        assign_all, traj = {}, np.zeros((n_frames, a.n_people, 3))
        for order in (range(f0, n_frames), range(f0, -1, -1)):
            tracks = [p.copy() for p in tracks0]
            for f in order:
                asg, tracks = step(inst, cams, cam_names, f, tracks, a.n_people, app, a.w_app)
                assign_all[f] = asg; traj[f] = tracks
        return assign_all, traj

    assign_all, traj = track()
    if a.videos:   # 2nd pass with appearance (clothing) models learnt around the init frame
        add_appearance(inst, a.videos, cam_names)
        app = app_models(assign_all, cam_names, a.n_people, f0, a.app_win)
        A1 = {(f, c, k): d['src_id'] for f in assign_all for c in cam_names for k, d in assign_all[f][c].items()}
        assign_all, traj = track(app)
        A2 = {(f, c, k): d['src_id'] for f in assign_all for c in cam_names for k, d in assign_all[f][c].items()}
        print(f'appearance pass: {len(app)} (cam, track) models; assignments changed vs pass 1: '
              f'{sum(A1.get(key) != v for key, v in A2.items())} of {len(A2)}')

    # write repaired masks (copy everything else so the dir is a drop-in ma_masks take dir)
    if os.path.exists(a.masks_out): shutil.rmtree(a.masks_out)
    shutil.copytree(a.masks_in, a.masks_out, ignore=shutil.ignore_patterns('masks', 'masked_outputs'))
    stats = {}
    for c in cam_names:
        os.makedirs(f'{a.masks_out}/{c}/masks', exist_ok=True); n_w = np.zeros(a.n_people, int); n_switch = 0; prev = {}
        for f in range(n_frames):
            for k, d in assign_all[f][c].items():
                shutil.copy(d['path'], f'{a.masks_out}/{c}/masks/mask_{f:04d}_{k + 1:02d}.png'); n_w[k] += 1
                if k in prev and prev[k] != d['src_id']: n_switch += 1
                prev[k] = d['src_id']
        stats[c] = dict(frames_written_per_person=n_w.tolist(), src_id_changes=n_switch)
        print(f'{c}: frames written per person {n_w.tolist()} / {n_frames}; source-ID changes corrected {n_switch}')
    np.save(f'{a.masks_out}/actor_traj_world.npy', traj)
    json.dump(dict(init_frame=f0, init_residual_m=res, per_cam=stats), open(f'{a.masks_out}/id_repair_report.json', 'w'), indent=2)
    open(f'{a.masks_out}/DONE', 'w').close()


if __name__ == '__main__':
    main()
