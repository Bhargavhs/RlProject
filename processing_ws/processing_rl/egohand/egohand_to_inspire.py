"""EgoHand (NVIDIA, SOMA-25 hand joints from the egocentric GoPros) -> Inspire DFQ finger targets per take.

Per actor (ego cam C / H) and hand (L / R), on the exo master timeline of each take:
  hand_q   (N, 12)  actuated Inspire targets, L then R, each [thumb_yaw, thumb_pitch, index, middle, ring, pinky] (rad)
  hand_conf (N, 2)  reliability in [0, 1] per hand (L, R); low = the estimate is missing / unreliable and the
                     downstream grasp synthesis should take over
  curl     (N, 2, 5) raw human curl angles (thumb..little, rad), for diagnostics
Mapping (reasoning-based, no paper): a finger's curl = sum of the bend angles between its consecutive bones
(MCP + PIP + DIP). An Inspire finger's proximal and intermediate joints are coupled 1:1, so its total bend is
2q; q = clip(curl * FINGER_GAIN / 2, 0, 1.7). Thumb pitch from the thumb's MCP + IP bend (the intermediate and
distal joints follow at x1.6 / x2.4), thumb yaw from the thumb metacarpal's opposition angle out of the palm plane.
Reliability: keypoint presence (mean over joints), the prediction being there at all, the bbox not being
truncated at the image border, and temporal consistency (frames whose q jumps against a median filter are
down-weighted). Low-reliability frames keep a gap-filled q (interpolated) but low conf.
Own hands only (2026-11-16 v2): wrist low in the image (head-mounted cam) AND the wrist not on a detected person's wrist
(person_pose.py, YOLO pose); EgoHand QC flags drop a frame, except 'root_off_frame' when >= 75% of the finger joints are in
the image (the wearer's grasping hand often has its wrist just below the frame). Previous version: egohand_to_inspire_v1.py.
SOMA-25: wrist 0; thumb 1-4; index 5-9; middle 10-14; ring 15-19; little 20-24 (base -> tip).

Usage: python egohand_to_inspire.py --results <egohand out dir for EgoCam_X> --cam EgoCam_C --timing work/timing.json
          --takes work/takes.json --out <dir>   (writes <out>/<take>/hand_<cam>.npz)
       On a clip cut from the raw video at raw frame F0: add --frame_offset F0 --only_takes <take> (and --save_kp for the
       camera-frame SOMA-25 keypoints, used by hoi/tools/egohand_to_dex3.py --kp_key hand_kp_cam).
"""
import argparse, json, os
import cv2
import numpy as np
from scipy.signal import medfilt, savgol_filter
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'handover'))
from exo_time import exo_to_disp

FINGERS = {'thumb': [0, 1, 2, 3, 4], 'index': [0, 5, 6, 7, 8, 9], 'middle': [0, 10, 11, 12, 13, 14],
           'ring': [0, 15, 16, 17, 18, 19], 'little': [0, 20, 21, 22, 23, 24]}
FINGER_GAIN = 3.4 / 4.0     # human fist ~4.0 rad total curl over MCP+PIP+DIP -> Inspire 2 x 1.7
Q_LO = np.array([-0.1, -0.1, 0, 0, 0, 0]); Q_HI = np.array([1.3, 0.6, 1.7, 1.7, 1.7, 1.7])


def bend(a, b, c):
    u, v = b - a, c - b
    cs = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-9)
    return np.arccos(np.clip(cs, -1, 1))


def curls(J):
    """J (n, 25, 3) wrist-relative -> (n, 5) curl per finger, from the first finger joint after the metacarpal."""
    out = []
    for name, ids in FINGERS.items():
        P = J[:, ids]
        k0 = 1 if name == 'thumb' else 2  # long fingers: bends at MCP (ids[2]), PIP, DIP; thumb: MCP, IP
        out.append(sum(bend(P[:, i - 1], P[:, i], P[:, i + 1]) for i in range(k0 + 1 if name == 'thumb' else k0, len(ids) - 1)))
    return np.stack(out, -1)


def thumb_yaw(J):
    """Opposition: angle of the thumb metacarpal (wrist -> thumb base 2) out of the palm plane, toward the palm side."""
    w, i5, l20, m10 = J[:, 0], J[:, 5], J[:, 20], J[:, 10]
    x = m10 - w; x /= np.linalg.norm(x, axis=-1, keepdims=True)
    side = i5 - l20
    n = np.cross(x, side); n /= np.linalg.norm(n, axis=-1, keepdims=True)  # palm normal (sign fixed per hand below)
    t = J[:, 2] - J[:, 1]; t /= np.linalg.norm(t, axis=-1, keepdims=True)
    return np.arcsin(np.clip((t * n).sum(-1), -1, 1)), n


def to_q(J, is_left):
    c = curls(J)
    yaw, _ = thumb_yaw(J)
    yaw = yaw if is_left else -yaw          # mirror: the cross product flips with handedness (EgoHand: left +, right -)
    q = np.zeros((len(J), 6))
    q[:, 0] = np.clip(1.3 * (yaw - 0.3) / 0.6, Q_LO[0], Q_HI[0])   # ~0.3 rad (thumb along the palm) -> 0, ~0.9 rad (opposed) -> 1.3
    q[:, 1] = np.clip(c[:, 0] / (1.6 + 2.4 + 1.0) * 1.0, Q_LO[1], Q_HI[1])  # thumb MCP+IP bend vs the coupled chain
    q[:, 2:] = np.clip(c[:, 1:] * FINGER_GAIN / 2, 0, 1.7)
    return q, c


def main():
    ap = argparse.ArgumentParser()
    for k in ('results', 'cam', 'timing', 'takes', 'out'): ap.add_argument('--' + k, required=True)
    ap.add_argument('--kb4', required=True, help='KB4 intrinsics json of the raw ego video')
    ap.add_argument('--own_v0', type=float, default=420, help='own-hand gate: wrist image row (px) where own-ness starts (420 = hand_over_test; the carry holds hands higher)')
    ap.add_argument('--width', type=int, default=1920); ap.add_argument('--height', type=int, default=1080)
    ap.add_argument('--frame_offset', type=int, default=0, help='raw ego frame of the results\' frame 0 (EgoHand run on a clip '
                    'cut from the raw video at this frame); added to the frame indices before the exo <-> ego mapping')
    ap.add_argument('--only_takes', nargs='*', default=None, help='write only these takes (e.g. the ones a clip covers)')
    ap.add_argument('--save_kp', action='store_true', help='also save hand_kp_cam (N, 2, 25, 3): SOMA-25 joints in the camera '
                    'frame (joints + cam_t) of the nearest ego frame per exo frame, NaN where no kept prediction')
    ap.add_argument('--self_bottom', type=float, default=0, help='partner check v2 (0 = off, the v1 rule): a detected person '
                    'whose box reaches within this many px of the image bottom and shows no face keypoint (COCO 0-4) is the WEARER '
                    '(YOLO detects the wearer\'s own torso + arms from the head cam, wrists on the own hands) and is ignored; every '
                    'other detected person counts, even without head / shoulder keypoints (partners seen from above). '
                    'carry_table_4: 60 (the L helmet brim hides the bottom rows: wearer box ends at y~1048)')
    ap.add_argument('--rot180', action='store_true', help='EgoHand ran on the 180-deg-rotated video (camera mounted upside '
                    'down; --kb4 = the rotated intrinsics, so all image-space gates work in the upright view): hand_kp_cam is '
                    'rotated back into the RAW camera frame (x, y -> -x, -y)')
    a = ap.parse_args()
    tim = json.load(open(a.timing)); ex = tim['exo']; eg = tim[a.cam]
    kb = json.load(open(a.kb4)); KM = np.array(kb['camera_matrix']['matrix_3x3'], dtype=np.float64)
    KD = np.array(kb['distortion_coefficients'], dtype=np.float64).reshape(4, 1)
    takes = json.load(open(a.takes))['takes']
    if a.only_takes: takes = [t for t in takes if t['name'] in a.only_takes]
    per_hand = {}
    n_ego = None
    for h, side in ((0, 'left'), (1, 'right')):
        f = os.path.join(a.results, f'{side}_results.npz')
        R = np.load(f, allow_pickle=True)
        if 'joints' not in R.files:   # EgoHand writes a file without predictions when that hand had no box at all
            print(f'{side}: no predictions')
            e = np.zeros(1)   # one placeholder row on a frame that never matches (rows index 0 when nothing matches)
            per_hand[h] = dict(fr=np.array([-10**9]), kp=np.full((1, 25, 3), np.nan), q=np.zeros((1, 6)), c=np.zeros((1, 5)),
                               pres=e, cam_t=np.ones((1, 3)), wrist_v=e, partner=e)
            continue
        fr = np.array([int(x) for x in R['frame_names']])
        J = R['joints'].astype(np.float64)
        q, c = to_q(J, side == 'left')
        pres = R['pred_kp2d_crop_presence'].mean(1) if 'pred_kp2d_crop_presence' in R.files else np.ones(len(fr))
        X = (J + R['cam_t'][:, None, :]).reshape(-1, 1, 3)
        uv, _ = cv2.fisheye.projectPoints(X, np.zeros(3), np.zeros(3), KM, KD)
        qcf = os.path.join(a.results, 'quality_control.json')   # EgoHand --postprocessing_qc per-frame flags
        uv = uv.reshape(len(J), -1, 2)
        bad = set()
        if os.path.exists(qcf):
            for reason, lst in json.load(open(qcf)).get('frames', {}).get(side, {}).items():
                if reason == 'root_off_frame':
                    # the wrist is just off the image (typically the wearer's own hand at the bottom edge) but the fingers
                    # can be fully visible (2026-11-16: C's pickup grasp was all 'root_off_frame'): drop only if fingers are off too
                    ins = {f: i for i, f in enumerate(fr)}
                    for x in lst:
                        i = ins.get(int(x))
                        if i is None: continue
                        p = uv[i, 1:]
                        if ((p[:, 0] >= 0) & (p[:, 0] < a.width) & (p[:, 1] >= 0) & (p[:, 1] < a.height)).mean() < 0.75:
                            bad.add(int(x))
                else:
                    bad.update(int(x) for x in lst)
        ok = np.array([f not in bad for f in fr])
        print(f'{side}: {len(bad)} QC-dropped frames')
        # someone else's hand: its wrist sits on a detected person's wrist (YOLO pose, person_pose.py). The wearer never shows up
        # as a person in their own head-mounted view, only as forearms.
        partner = np.zeros(len(fr))
        pf = os.path.join(a.results, 'persons.npz')
        if os.path.exists(pf):
            Pp = np.load(pf); pidx = {f: i for i, f in enumerate(Pp['frames'])}
            for i, f in enumerate(fr):
                j = pidx.get(f)
                if j is None: continue
                kp = Pp['kp'][j]
                # a real other person shows a head or shoulders (COCO 0-6); YOLO also fires on the wearer's own forearms /
                # hands at the image bottom, with no head or shoulders: those are not people
                if a.self_bottom > 0:   # v2: drop the wearer (box at the image bottom, no face); every other person counts
                    face = (kp[:, :5, 2] > 0.5).any(1)
                    wearer = (Pp['box'][j][:, 3] >= a.height - a.self_bottom) & ~face
                    real = ~wearer & (Pp['box'][j][:, 4] > 0)
                else:
                    real = ((kp[:, :7, 2] > 0.5).sum(1) >= 2) & (Pp['box'][j][:, 4] > 0)
                kw = kp[real][:, [9, 10]].reshape(-1, 3)      # COCO left / right wrist of every real person
                kw = kw[kw[:, 2] > 0.3]
                if not len(kw): continue
                hand_px = np.linalg.norm(uv[i, 10] - uv[i, 0]) + 1e-6   # wrist -> middle MCP, px
                d = np.linalg.norm(kw[:, :2] - uv[i, 0], axis=-1).min()
                partner[i] = np.clip(1.5 - d / hand_px, 0, 1)    # within 0.5 hand lengths: partner; beyond 1.5: no evidence
        else:
            print(f'WARNING: {pf} missing (run person_pose.py) -> no partner-hand check')
        # frame indices so far are the results' own (clip) frames (QC json, persons.npz use them too); shift to raw ego frames
        per_hand[h] = dict(fr=fr[ok] + a.frame_offset, kp=(J + R['cam_t'][:, None, :])[ok], q=q[ok], c=c[ok], pres=pres[ok], cam_t=R['cam_t'][ok], wrist_v=uv[ok, 0, 1], partner=partner[ok])
        print(f'{side}: partner-claimed {int((partner[ok] > 0.5).sum())} of {int(ok.sum())} kept frames')
        print(f'{side}: {len(fr)} predictions, presence median {np.median(pres):.2f}')
    bbox_dir = os.path.dirname(a.results.rstrip('/'))
    for tk in takes:
        f_exo = np.arange(tk['exo_start'], tk['exo_end'])
        disp = exo_to_disp(ex, f_exo)
        ego_f = np.round((disp - eg['offset']) * eg['fps']).astype(int)
        N = len(f_exo); Q = np.zeros((N, 12)); C = np.zeros((N, 2)); CU = np.zeros((N, 2, 5)); PART = np.zeros((N, 2))
        KP = np.full((N, 2, 25, 3), np.nan)
        for h in (0, 1):
            d = per_hand[h]; idx = {f: i for i, f in enumerate(d['fr'])}
            have = np.array([f in idx for f in ego_f])
            rows = np.array([idx.get(f, 0) for f in ego_f])
            KP[have, h] = d['kp'][rows[have]]
            q = d['q'][rows]; c = d['c'][rows]; conf = np.where(have, np.clip((d['pres'][rows] - 0.3) / 0.5, 0, 1), 0.0)
            # hands very close to the camera / far off-axis are often truncated: down-weight depth < 0.15 m
            conf *= np.where(have, np.clip((d['cam_t'][rows][:, 2] - 0.1) / 0.1, 0, 1), 0)
            # own hands only. EgoHand's depth is a learned prior (it puts a bystander's hand ~4 m away at 0.6 m) and the
            # detector boxes are size-smoothed, so neither separates own / partner hands. Image position does: the GoPro
            # is head-mounted looking forward-down, so the wearer's wrists project into the lower image (v > ~550 px
            # of 1080) while the partner's / bystanders' are higher (v < ~400 on hand_over_test take_03, checked by eye).
            v = d['wrist_v'][rows]
            own = np.clip((v - a.own_v0) / 150, 0, 1)
            # partner check, dilated by +-3 frames (YOLO misses some frames)
            pc = np.where(have, d['partner'][rows], 0)
            pc = np.max(np.stack([np.roll(pc, s) for s in range(-3, 4)]), 0)
            own = own * (1 - pc)
            PART[:, h] = pc
            conf *= np.where(have, own, 0)
            have &= own > 0.3
            if have.sum() >= 2:   # fill gaps by interpolation (conf stays 0 there)
                t = np.arange(N)
                for j in range(6): q[~have, j] = np.interp(t[~have], t[have], q[have, j])
                # temporal consistency: residual vs a median filter
                med = np.stack([medfilt(q[:, j], 7) for j in range(6)], 1)
                jump = np.abs(q - med).max(1)
                conf *= np.clip(1 - (jump - 0.25) / 0.35, 0, 1)
                if N >= 9: q = savgol_filter(q, 9, 2, axis=0)
            else:
                q[:] = np.array([0, 0.5, 0, 0, 0, 0])  # Inspire preshape-ish
            Q[:, 6 * h:6 * h + 6] = np.clip(q, Q_LO, Q_HI); C[:, h] = conf; CU[:, h] = c
        od = os.path.join(a.out, tk['name']); os.makedirs(od, exist_ok=True)
        if a.rot180: KP[..., :2] *= -1   # upright (rotated) camera frame -> raw camera frame
        extra = dict(hand_kp_cam=KP.astype(np.float32), kp_note='SOMA-25 joints, camera frame (m), L then R'
                     + (' (raw camera frame; EgoHand ran on the 180-deg-rotated video)' if a.rot180 else '')) if a.save_kp else {}
        if a.rot180: extra['rot180'] = True
        if a.frame_offset: extra['frame_offset'] = a.frame_offset   # ego_frames are raw; results/clip frame = ego_frames - offset
        np.savez(os.path.join(od, f'hand_{a.cam}.npz'), hand_q=Q.astype(np.float32), hand_conf=C.astype(np.float32),
                 curl=CU.astype(np.float32), partner=PART.astype(np.float32), exo_frames=f_exo, ego_frames=ego_f,
                 order='L,R x [thumb_yaw, thumb_pitch, index, middle, ring, pinky]', **extra)
        print(f"{tk['name']} {a.cam}: conf>0.5 L {np.mean(C[:, 0] > 0.5):.2f} R {np.mean(C[:, 1] > 0.5):.2f} | "
              f"q mean L {Q[:, :6].mean(0).round(2)} R {Q[:, 6:].mean(0).round(2)}")


if __name__ == '__main__':
    main()
