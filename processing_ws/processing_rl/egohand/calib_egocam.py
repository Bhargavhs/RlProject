"""Head-to-GoPro calibration from SMPL-X (exo) + EgoHand (ego), and the per-frame own-hand check it enables.

The ego GoPro is rigidly head-mounted, so its pose = head frame (from SMPL-X joints: head 15, neck 12, eyes 23/24)
composed with one fixed offset (t, R) per actor. We fit that 6-DoF offset by robust least squares: EgoHand's 2D
wrists (its 3D wrist projected through the KB4 fisheye model) should coincide with the wearer's own SMPL-X wrists
projected into the camera. Partner / bystander hands, and EgoHand failures, are outliers under the soft-L1 loss.
Afterwards, own_hand_dist() gives per prediction the pixel distance between EgoHand's wrist and the wearer's own
projected wrist of the same side; egohand_to_inspire.py gates hand_conf on it. Reasoning-based (no paper).

Usage: python calib_egocam.py --results out/EgoCam_C --cam EgoCam_C --actor 0 --kb4 intrinsics_EgoCam_C_kb4.json
          --timing ../handover/work/timing.json --takes ../handover/work/takes.json --export ../export/hand_over_test
          --out calib_EgoCam_C.json
"""
import argparse, json, os
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

WRIST = {'left': 20, 'right': 21}


def head_frames(J):
    """J (N,127,3) SMPL-X joints -> (p (N,3), R (N,3,3)) with columns [right-ish, up, forward]."""
    p = J[:, 15]
    u = J[:, 15] - J[:, 12]; u /= np.linalg.norm(u, axis=-1, keepdims=True)
    em = 0.5 * (J[:, 23] + J[:, 24])
    f = em - p; f -= (f * u).sum(-1, keepdims=True) * u; f /= np.linalg.norm(f, axis=-1, keepdims=True)
    r = np.cross(u, f)   # right-handed [r, u, f]; r points to the person's LEFT
    return p, np.stack([r, u, f], -1)


def load_pairs(a, ex, eg, takes):
    """Collect per (ego frame, side): EgoHand 2D wrist, own SMPL-X wrist (world), head frame."""
    kb = json.load(open(a.kb4)); K = np.array(kb['camera_matrix']['matrix_3x3'], float); D = np.array(kb['distortion_coefficients'], float).reshape(4, 1)
    rows = []
    for side in ('left', 'right'):
        R = np.load(os.path.join(a.results, f'{side}_results.npz'), allow_pickle=True)
        fr = np.array([int(x) for x in R['frame_names']])
        X = (R['joints'][:, 0] + R['cam_t']).reshape(-1, 1, 3).astype(float)
        uv = cv2.fisheye.projectPoints(X, np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)
        pres = R['pred_kp2d_crop_presence'].mean(1) if 'pred_kp2d_crop_presence' in R.files else np.ones(len(fr))
        idx = {f: i for i, f in enumerate(fr)}
        for tk in takes:
            E = np.load(os.path.join(a.export, f"{tk['name']}.npz"))
            J = E['joints'][a.actor].astype(float); p_h, R_h = head_frames(J)
            f_exo = np.arange(tk['exo_start'], tk['exo_end'])
            ego_f = np.round((ex['s'] * f_exo + ex['o'] - eg['offset']) * eg['fps']).astype(int)
            for k, e in enumerate(ego_f):
                if e in idx and pres[idx[e]] > 0.6:
                    rows.append((side, tk['name'], k, int(e), uv[idx[e]], J[k, WRIST[side]], p_h[k], R_h[k]))
    return rows, K, D


def project(Xw, p_h, R_h, t, Rc, K, D):
    C = p_h + R_h @ t
    Rcw = R_h @ Rc                      # camera axes in world
    Xc = (Xw - C) @ Rcw                 # world -> camera (row vectors)
    if Xc[2] <= 0.02: return np.array([1e4, 1e4])
    return cv2.fisheye.projectPoints(Xc.reshape(1, 1, 3), np.zeros(3), np.zeros(3), K, D)[0].reshape(2)


def fit(rows, K, D):
    def res(x):
        t, Rc = x[:3], Rot.from_rotvec(x[3:]).as_matrix()
        return np.concatenate([project(X, p, R, t, Rc, K, D) - uv for _, _, _, _, uv, X, p, R in rows])
    best = None
    for sx in (-1,):                    # camera x (image right) = person's right = -r
        for pitch in (0, 20, 40, 60):   # GoPro tilted down: rotate about the head x axis so the optical axis tips toward -u
            R0 = np.stack([[sx, 0, 0], [0, -1, 0], [0, 0, 1.0]], 1)   # columns: cam x, y (down), z (forward) in head coords
            R0 = Rot.from_euler('x', pitch, degrees=True).as_matrix() @ R0
            x0 = np.r_[0.0, 0.05, 0.08, Rot.from_matrix(R0).as_rotvec()]
            r = least_squares(res, x0, loss='soft_l1', f_scale=40.0, max_nfev=200)
            med = np.median(np.linalg.norm(r.fun.reshape(-1, 2), axis=1))
            print(f'  init sx {sx:+d} pitch {pitch:2d}: median reproj {med:.0f} px')
            if best is None or med < best[1]: best = (r.x, med)
    return best


def main():
    ap = argparse.ArgumentParser()
    for k in ('results', 'cam', 'kb4', 'timing', 'takes', 'export', 'out'): ap.add_argument('--' + k, required=True)
    ap.add_argument('--actor', type=int, required=True, help='0 = C, 1 = H (export actor order)')
    a = ap.parse_args()
    tim = json.load(open(a.timing)); ex, eg = tim['exo'], tim[a.cam]; takes = json.load(open(a.takes))['takes']
    rows, K, D = load_pairs(a, ex, eg, takes)
    print(f'{a.cam}: {len(rows)} wrist observations')
    rng = np.random.default_rng(0)
    # seed with likely-own detections: the wearer's wrists project low in the head-mounted view (v > 550 px); the
    # partner's / bystanders' hands, which dominate some clips, are mostly higher up and would swamp the robust loss
    own = [r_ for r_ in rows if r_[4][1] > 550]
    print(f'  {len(own)} low-in-frame observations used for the fit')
    sub = [own[i] for i in rng.choice(len(own), min(1500, len(own)), replace=False)]
    x, med = fit(sub, K, D)
    t, Rc = x[:3], Rot.from_rotvec(x[3:]).as_matrix()
    d = np.array([np.linalg.norm(project(X, p, R, t, Rc, K, D) - uv) for _, _, _, _, uv, X, p, R in rows])
    print(f'fit: t_head_cam {np.round(t, 3)} m | all obs reproj px p25/50/75: {np.percentile(d, [25, 50, 75]).round(0)} | '
          f'inliers (<100 px) {np.mean(d < 100):.2f}')
    json.dump(dict(cam=a.cam, actor=a.actor, t_head_cam=t.tolist(), R_head_cam=Rc.tolist(), median_px=float(np.median(d)),
                   inlier_frac_100px=float(np.mean(d < 100)), head_frame='SMPL-X: origin joint 15, cols [r=cross(u,f) (left), u=15-12, f=eyes-mid fwd]'),
              open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
