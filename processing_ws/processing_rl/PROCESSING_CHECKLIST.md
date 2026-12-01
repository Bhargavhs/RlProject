# Processing a new RL_Project session: checklist and lessons (2026-11-26)

What to check, in order, when a capture session (`multiagent-video-data/RL_Project/<session>/`) goes from video to a
SuperMimic training reference. Each item says why. Built from the bottle handover (hand_over_test, FEATS Feat 3) and the
table lift (carry_table_test, Feat 4-5); reviewed against FEATS, handoff notes, memory and the data-side READMEs.
History: `supermimic_vibed/.worktrees/hoi/FEATS.md` (`hoi/` below), `hoi/handoff/handover_take03.md`. Raw format:
`multiagent-video-data/RL_Project/CLAUDE.md`. Pipeline commands: `handover/README.md`. Object tracking:
`object_track/README.md`, `SUMMARY.md`.

## 1. Inputs before anything runs

- [ ] `cam_{1,2,3}.mp4` frame-locked: identical frame counts (`ffprobe -count_packets`); all decode to the end.
- [ ] `cam_{1,2,3}.npz` exo intrinsics (calibrated at 1280x720; scale K x1.5). Unchanged since hand_over_test.
- [ ] `extrinsics.json` of THIS rig setup. hand_over_test and carry_table_test each have their own; the rig moved on
      2026-11-22 (cam_2 4.7 m / 70 deg) and the four sessions after it (carry_table_4_agent_test, new_hand_over_test,
      new_carry_table_test, robot_carry_test) share one new file.
- [ ] Ego videos: `EgoCam_<X>.MP4` (hand_over_test) or `Ego_Cam_<X>.MP4` (later sessions); one `ego_cam_<x>.json` per
      ego camera (Kannala-Brandt). C / H: the hand_over_test calibration (same GoPros). L / R (4-agent): 2026-11-25.
- [ ] Object meshes in `object_scans/<object>/`, `.obj` in METRES:
  - tables **Y-up**, split into named parts with the top separate: `table/table.obj` (pedestal table of carry_table_test,
    `wood_top`), `rolling_table/rolling_table.obj` (long folding table on casters, `Rounded_maple_tabletop`).
  - bottles **Z-up**, axis z, base at z = 0: `bottle/teal_bottle_meters.obj`, `olive_bottle/olive_bottle.obj`.
  - missing (2026-11-26): the small wheeled robot of robot_carry_test.
- [ ] Object-specific constants in the tracking code must be updated for a NEW object (they are hard-coded):
  - `object_track/bt_common.py`: bottle `MESH` path and `teal_mask` (HSV hue ~93, saturated; jeans are hue ~102). The olive
    bottle needs its own mask; check it against clothing and table colours.
  - `object_track/track_table.py` (`TOP_Z = 0.832`, `HX, HY, THK = 0.426, 0.26, 0.031`, caster points 0.316 / 0.239,
    a 4-palm prior for 2 actors), `object_track/table_touchdown.py` (same casters), `egohand/ego_table_fit.py` and
    `ego_table_grasp.py` (0.852 x 0.52 m top): all are the pedestal table. The folding table needs its own numbers.
  - `hoi/tools/retarget_table.py`: `TOP_Z0, HX0, HY0, THK0` and the part names it keeps (`wood_top`, `column`, ...).
- [ ] Sync code (BitCode laptop) shown at the session START and END on every camera: the exo clock is only pinned where
      the code was seen (hand_over_test had it at the start only).
- [ ] GPU / RAM: the GPU is shared with root training jobs (`nvidia-smi` first); host RAM 30 GB, so the RL MaMMA presets
      keep SAM2 frames on the GPU (`mamma_presets/sam2_gpu_video.yaml`), else ma_masks is OOM-killed.

## 2. Timing, takes, identities, MaMMA

- [ ] Exo files are stamped 30 fps but really ~23.78 fps (variable). Fit the exo clock with `handover/fit_timing.py`, not
      bitcode-align's own fit. If one line leaves large residuals (carry_table_test: +-250 ms), use the piecewise knots
      (`exo_time.py`, `knots_f` / `knots_d`; +-30 ms at sightings). Between sightings the clock is interpolated.
- [ ] Takes: C's ego camera goes fully black between takes; H covers theirs (palm, dims to ~60-80 luma) at session start
      and end. Not always: in carry_table_test H never covered at the start -> `segment_takes.py --session_start <s>
      --n_exo <frames>` (default `--n_exo` is hand_over_test's 5505). A black-segment count of C's ego luma is a quick
      take-count check. New protocols (4 agents, robot carry) may differ: confirm who covers.
- [ ] MaMMA identity swaps: check per camera (`handover/repair_2d_ids.py`, out-tag `rl_fix`). carry_table_test cam_2
      swapped two people on frames 0-148 and turned one fitted body front-to-back. Re-run with a new out-tag; the runner
      skips steps whose DONE exists (copy the `ma_cap` dir to the new tag). 4 people (carry_table_4_agent_test): expect
      more swaps; downstream code assumes 2 actors labelled C / H.
- [ ] Actor labels: check C / H per take (carry_table_test take_05 was swapped; fixed with `export_take_rl.py --c_body 0`).
      Use clothing (C plain black jacket, H adidas track jacket in carry_table_test) and standing spot, and check hip yaw
      is consistent over the take.
- [ ] Review the MaMMA overlay (`mamma/output/ma_vis/<tag>/<dataset>/<take>/preview.mp4`) before using a take.
- [ ] Take selection (user): SuperMimic is trained on ONE take per task; pick a robot-friendly one (section 6) and process
      others only if needed. A first take can be a rehearsal (carry_table_test take_01 had a third person).

## 3. Floor: is the SMPL-X world level? (CHECK EVERY SESSION)

carry_table_test's world was tilted 4.4 deg along the carry: the people's lowest foot rose 8 cm per metre walked, the table
track rested 10.7 cm high after 1.4 m, and every table reference floated 5-17 cm off the floor, so the trained robots slid
their feet. hand_over_test is tilted 2.29 deg (take_03), which explains its open "H's feet +5.5 cm above the floor" note;
the bottle-handover references, bottle tracks and `session_table_pose` were all built in that tilted world.
`fit_floor.py` (feet -> head direction of standing people) did not catch either. A floor fit made before the ID repair is
also contaminated (feet 11 cm low in carry_table_test): repair IDs first, then fit.

- [ ] After export, fit a plane to the LOWEST foot point per person and frame (SMPL-X joints 60/62/63/65 = toes / heels),
      lower envelope, all people and frames (gives 4.41 deg for carry_table_test take_05, 2.29 deg for hand_over_test
      take_03, residual 0.2 cm in both):

```python
import numpy as np
J = np.load("export/<session>/take_XX.npz")["joints"]            # (people, N, 127, 3)
SOLE = np.array([60, 62, 63, 65])
F = np.concatenate([J[a][np.arange(J.shape[1]), SOLE[np.argmin(J[a][:, SOLE, 2], -1)]] for a in range(len(J))])
keep = np.ones(len(F), bool)
for _ in range(4):                                               # keep the planted feet, drop swing feet
    c = np.linalg.lstsq(np.c_[F[keep, :2], np.ones(keep.sum())], F[keep, 2], rcond=None)[0]
    r = F[:, 2] - np.c_[F[:, :2], np.ones(len(F))] @ c
    keep = r < np.percentile(r, 40)
print("dz/dx %.4f dz/dy %.4f -> %.2f deg, residual %.1f cm" % (c[0], c[1], np.degrees(np.arctan(np.hypot(c[0], c[1]))), r[keep].std() * 100))
```

- [ ] Above ~1 deg: fix it, preferably on the data side, before object tracking: the world frame / extrinsics
      (`../processing/extrinsics_refine/refine_extrinsics_ba.py`, bundle adjustment on ma_2d landmarks, fixed a shared
      ~5 deg pitch in the 26-7-8 data). Worth running once for the new rig: four sessions share its extrinsics.
      MaMMA caches world->cam extrinsics in `ma_cap/<tag>/.../gt/cam_*.npz`: rewrite them when the world frame changes.
      Reference-side fallback for tables only: `hoi/tools/retarget_table.py --level`; `retarget_carry.py` /
      `retarget_handover.py` do not have it.
- [ ] Objects resting on the floor at the start AND end of a take sit at floor height in the (leveled) world.

## 4. Object tracking

- [ ] Bottle (`object_track/`, README): multi-view silhouette tracker + hand attachment. QC from hand_over_test: multi-view
      IoU ~0.9 on cam_2/3 (cam_1 0.63-0.82), no lost frames, acceleration p95 ~2-3 m/s^2, jitter < 2 mm, palm-to-surface
      while held 1-4 cm median (7-10 cm p90). Holder labels: palm distance, 6 cm on / 10 cm off. The tracker labels ONE
      holding hand per frame, so a two-hand transfer looks like an instant regrasp: count a hand as holding while its palm
      is within 2 cm of the surface. Low-confidence single-holder frames are pulled onto the hand pose (circular for
      grip analysis). Spin about the bottle axis is unobservable: compare grasps relative to the hand.
- [ ] Table (`track_table.py`): silhouette-dominant (`--w_hand 0.3 --hand_tol 0.08 --w_prior 0 --no_sam2 --rounds 1`);
      a strong palm-to-edge constraint dragged the table (wrong yaw and height at set-down). `--held_edges long|short` must
      match how the actors hold it; recheck the palm prior with 4 actors. Table pose for the session is fitted once
      jointly (`fit_table.py --K 4`, union of per-part hulls, telescoping height offset `dh`: the pedestal table ran 8.6 cm
      low); the first SAM2 prompt is a point on the top next to the resting object.
- [ ] Touchdown (`table_touchdown.py`): every take ends with the table on the floor; only the touchdown time is unknown.
      Detection falls back to the last frame with a WARNING (`--touchdown`, `--lower_start` override). The resting pose
      is held fixed (the track jittered 2-4 cm). Confirm touchdown against the video, not the metrics.
- [ ] Resting objects: a bottle base 0-2 cm above the fitted tabletop.

## 5. Hands: what EgoHand is used for

EgoHand (NVIDIA, ego cameras): detector without box smoothing (`configs/rtdetr_sparse.yaml`; smoothed boxes drifted onto
the partner's hand or the table and EgoHand hallucinated hands there), `--postprocessing_qc`, own-hand check (wrist low in
the image + YOLO-pose partner-wrist test, `egohand/person_pose.py`; keep `root_off_frame` frames when >= 75% of the finger
joints are visible). A partner's hand low in the wearer's view can still pass. Its depth is a learned prior, and a
head-to-GoPro calibration failed (MaMMA locks the head), so there is no world-frame ego camera.

| use EgoHand for | do not use it for |
|---|---|
| finger shape relative to the own palm where the hand is visible (`hoi/tools/egohand_to_dex3.py`, 10-22 deg per digit) | hand position relative to the object (thumb "15-27 cm below the tabletop" in carry_table_test) |
| approach / release finger shape, weighted by confidence (`retarget_table.py --ego_q --w_ego 1`) | the grip when the fingers are occluded (under a tabletop): it fills them from its prior (~1.3-1.6 rad curl all take) |
| diagnostics of hand-object pose where both are in the ego view (bottle: `egohand/ego_hand_object.py`); not yet a training input (an axis-sign flip, and the robot arms could not reach the transferred grasps) | hold timing: use the SMPL-X palms (user, 2026-11-18) |
| thumb direction for opposition: use the whole thumb chain (`--thumb_ik`); the metacarpal alone read H's left thumb as unopposed | the hand ORIENTATION for an edge clamp on the robot: the EgoHand-oriented clamp (palm toward the edge) curled the Inspire fingers and put thumbs under the top on 3 of 4 hands |

Check: EgoHand fingers on the Dex3 during the table holds penetrated the top by ~1 cm on 3 of 4 hands and never reached
the underside (2026-11-22), while looking plausible in the ego image.

## 6. Reference: motion, grasp, collisions

- [ ] Robot-friendly motion (screen takes before building): no regrasp sliding along the object (C slid up the bottle to
      make room for H: Feat 3 was paused on that), wrists not at their extremes, no hand-hand collisions, the object path
      within robot reach (handover arms at 85-92% of reach, H's put-down beyond it).
- [ ] Scale: robot scale from the leg ratio (C 0.87, H 0.80, scene ~0.84); per-task config for layout / vertical / object
      size (`hoi/tools/configs/handover_take03.json`: `layout_xy_scale` 0.75). Don't shrink a bottle for an easier grip
      (6 cm bottle: worse, two-palm sideways clamp).
- [ ] Grip:
  - table / slab (edge clamp): synthesize a collision-free grip for the robot hand (`hoi/tools/inspire_edge_grasp.py`,
    hand-generic `SM_HAND=inspire|dex3`): flat palm-up, palm may tilt <= 60 deg (`--palm_cone_deg 60`), wrists inside
    80% of their range (`--wrist_frac 0.8`), flat fingers (`--w_flat 1000`). Dex3 needed a 1.5 cm top (`--top_thk 0.015`,
    a sim-only thinning; the real top is 2.6 cm at robot scale): at 2.6 cm the wrists sat at the 80% limit on 148-259
    frames.
  - bottle (Inspire): command the hold (finger residual on the reference closure + a closing primitive,
    `SM_FINGER_RESID=1`, `SM_FINGER_MARGIN`), a deep palm wrap beats thumb opposition on a ~7.6 cm bottle (3/3 vs 0/3 at
    mu 0.7), `SM_OBJ_REL_HANDS=1`. Copying human fingers left the fingertips 3-9 cm off (palm-only holds).
- [ ] Hold window: start the hold before the lift (`--hold_lead_s 1.0`; without it an 8k eval died at frame 27) and
      blend into it (`--hold_ramp 20`: grip-onset hand speed 1.95 -> 0.6 m/s).
- [ ] Collision as primitives: hands = MJCF boxes / capsules (`hoi/supermimic/hand_geom.py`), objects = one box per mesh
      part. Audit every reference with native geometry (`hoi/tools/audit_reference_collisions.py`, Dex3 / table aware):
      sphere fits missed 11-17 mm palm penetrations (bottle) and 2-5 mm (Dex3 palm in the top). Don't use
      `--box_surface 8` in the table stage 2 (pushes thumb and fingers 6-24 mm off). The kinematic 4-hand replay
      (`replay_hold_test.py`) crushes a jointly held table: it can't validate a clamp.
- [ ] Per hand on holds: which SIDE of the object each tip is on (distance-to-slab alone hid thumbs under the table;
      `hoi/tools/test_grasp_role.py`), contact gaps, wrist range (SONIC consumes the reference: inside 80%), slip along the
      object. `retarget_table.py --w_edge_u / --w_slip / --w_inside` pin the hands but twisted them (user judged that
      grasp worse): off.
- [ ] Timing edits are allowed if the motion stays (user): `hoi/tools/add_pauses.py`. For a handover, pause AT the
      release with every hand holding at the max of its weights over the lead window (naive frame repetition froze the
      receiver's hold weight mid-ramp, 0.79, and caused contact-lost terminations).
- [ ] Training form (tables): `hoi/tools/table_ref_to_train.py` (object frame = tabletop centre, dims = top half-extents,
      so the MDP's box SDF sees the slab; `--hold_close` per-joint closing margins). Sim check `hoi/tools/test_table_sim.py`
      (a resting table stays put). Contact budget +32 rows / +8 contacts per part (96 / 24 ran out of memory at 2048 envs).

## 7. Feet and body

- [ ] After leveling, check the reference feet while moving: one foot always planted (ankle at standing height), a moving
      foot leaves the floor. Leveled people may sidestep with 3-6 cm clearance and the retargeted robot then shuffles;
      `retarget_table.py --swing_clear 0.05` adds a 5 cm arc where the human ankle moves (> 0.25 m/s). Judge dragging by
      slide while the reference foot is planted, not by the share of time lifted.
- [ ] The body reward (BeyondMimic, 0.3 m std over 14 bodies) ignores few-cm foot errors (dex3_v6 ignored the swing
      arcs); ankle terms `SM_W_FOOT`, `SM_W_FOOT_SLIP` exist, untested on a level reference. The 26-7-8 box carry "walked
      cleanly" only because its humans shuffle: it does not show real steps work.

## 8. Before and during training

- [ ] Render the reference (`hoi/tools/render_table.py` / `render_handover.py`, human panel + close-ups) and get the
      user's review before the first training run on it. Train from scratch (user).
- [ ] Hands: Dex3-1 Rev A (`SM_HAND=dex3`, deploy gains kp 1.5 / kd 0.1, continuous 14-joint finger actions) or Inspire.
      Box-type objects: `SM_GRASP_V2=1 SM_GRASP_ROLE=1 SM_PAD_DIST=1` (the bottle-style opposition term can't be earned on
      an edge clamp). Common: `--term_anneal --psi 0.3`; release grace on contact / tilt terminations (they fired right
      at releases, so the second half of a take was never practised). Record the env in `logs/<run>/env.txt`.
- [ ] Friction: holds depended on generous friction (object mu 1.0-1.5 under SM_DEX, elliptic cone, impratio 10);
      evaluate at mu 1.0 and 0.7 too.
- [ ] Check-ins every 4k iterations (`hoi/tools/run_checkins_table.sh`; logs in `hoi/results/`, `logs/` is root-owned):
      3 deterministic evals from frame 0 per checkpoint; object error while held and at the end, tilt, pelvis drift,
      per-hand contact, feet. Compare runs at MATCHED iterations (4k results reversed by 8-12k several times; one bottle
      run regressed after 10k). Training curves hide acquisition failures. On a plateau: stop, evaluate the latest
      checkpoint 3x, diagnose.
- [ ] Never edit a shell script while a loop is running it (bash reads it incrementally).

Best table policy so far: `hoi/logs/table_take05_dex3_v5/ckpt_012000.pt` (leveled reference, Dex3, 1.5 cm top):
table 4.3-4.8 cm off while held, 4.6-5.5 cm at set-down, clamp on all four hands; feet still slide. Best bottle
checkpoint: `hoi/logs/handover_scratch_v9c_close` (20k), built on the 2.29 deg-tilted world.
