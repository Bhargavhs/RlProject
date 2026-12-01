# carry_table_4_agent_test: stage 1 (sync, takes, selection, undistort, MaMMA prep) — 2026-11-28

Raw: `multiagent-video-data/RL_Project/carry_table_4_agent_test/` (symlinked in `raw/`; `Ego_Cam_X.MP4` -> `EgoCam_X.MP4`).
Work: `work/` (timing, takes, logs, `peek/` images). Tools: `tools/contact_sheet.py` (per-take / per-frame contact sheets,
`--crop`). Originals of the edited pipeline scripts: `work/orig_scripts/`.
Not run yet: MaMMA, EgoHand, object tracking.

## Inputs
- Exo cam_1..3: 21922 frames each (frame-locked), stamped 30 fps. Ego C/H/L/R: 25708 / 25781 / 25522 / 25636 frames,
  29.97 fps, ~852-860 s. `extrinsics.json` identical to new_hand_over_test (cmp). Ego calib JSONs all Kannala-Brandt
  1920x1080.
- Task seen in the video: 4 people lift the long rolling folding table, carry/turn it a short way (~90 deg turn,
  1-2 m), and set it down; the table alternates between two spots (centre of the rig and near cam_3/cam_1).

## Sync / timing (`work/timing.json`)
- `bitcode-align --window 150 --no-join --dump-decodes` on all 7 (~12 min, run alongside brightness).
- BitCode shown at the START and END on every camera. Exo sightings: cam_1 140-460 / 18890-19092, cam_2 530-739 /
  19182-19502, cam_3 844-1166 / 19624-19915.
- `fit_timing.py --ego C,H,L,R`: exo piecewise knots (12 knots, 140-1166 and 18890-19915) residual p5/p95 -35/+40 ms;
  single line -233/+169 ms (rate wanders: 23.7 fps inside the start cluster vs 24.26 fps mean across the session).
  Ego constant offsets (display = t + offset): C +2.568 s (-10/+30 ms), H +5.289 s (-25/+9), L +11.704 s (-20/+27),
  R +6.980 s (-9/+29). bitcode-align drifts -8..-17 ppm on ego (≤ 14 ms over the session: ignored).
- All takes lie between the knots (frames 3397-18610) -> the exo clock there is linearly interpolated between the
  start and end sync clusters; error not measured, bounded loosely by the single-line ±200 ms. Takes closest to a knot
  have the best ego<->exo timing.

## Capture protocol (from ego luma, `work/peek/ego_luma.png`)
- **C** covers fully black between takes (34 covers, luma < 15), as in the 2-agent sessions. Some long covers
  (18, 25, 39, 51 s at display 174, 392, 473, 594 s) = pauses/resets between takes.
- **H** covers at session start (display 131.2-135.3 s) and end (763.0-765.5 s). This time the palm takes H's lens
  nearly black (min luma 3.5); the default relative detector (0.8 x 10 s median) finds exactly these two.
- **L and R never cover** (min luma 65 / 86).
- So the default `segment_takes.py` roles (session = H, take = C) apply unchanged.
- Before H's start cover (display ~45-131 s, exo ~1170-3390) people set up / stand; not segmented.

## Takes (`work/takes.json`): 33
- `segment_takes.py work/timing.json work work/takes.json --n_exo 21922 --expect 33`; 2 short spans (< 3 s, inside
  C's flickering covers at 347 s / 433 s) dropped. Durations 7.2-13.6 s (median ~9.5 s), 174-330 exo frames.
- Contact sheets: `work/peek/takes_crop_0{0..5}.jpg` (cam_2 crop, 8 frames/take, all 33); candidates densely in
  `cand_cam1_0{0,1}.jpg`, `cand_cam2_00.jpg`, `cand_cam3_00.jpg`.
- Every take looks like the same script with all 4 people present: table at rest -> 4 people lift -> carry/turn ->
  set down. No rehearsal with a different cast seen. take_28 is the longest (13.6 s).

## Selection (`work/takes_sel.json`): take_29..take_33
| take | exo frames | n | dur | frames before end-sync knot 18890 |
|---|---|---|---|---|
| take_29 | 16935-17123 | 188 | 7.7 s | 1767 (~73 s) |
| take_30 | 17232-17428 | 196 | 8.1 s | 1462 (~60 s) |
| take_31 | 17518-17692 | 174 | 7.2 s | 1198 (~49 s) |
| take_32 | 17775-17971 | 196 | 8.1 s | 919 (~38 s) |
| take_33 | 18327-18610 | 283 | 11.7 s | 280 (~12 s) |
- Why: they are the 5 takes closest to an exo sync cluster (the nearest start-side take, take_01, is ~92 s from the start
  knots), and in the stills each is a complete lift -> carry/turn -> set-down with all 4 holding the table; table at rest
  at both ends (take_33 ends with people standing back, hands off).
- Caveats: take_29 ends / take_30 starts with the table and people close to cam_3 (someone may be partly cut in cam_3;
  cam_1/cam_2 see them). "No regrasp sliding" was only checked on 6-12 stills per take, not on video.

## Undistort / split
- `undistort_split.py raw work/takes_sel.json <undist> <cam>` (one process per camera, in parallel) ->
  `multiagent-video-data/RL_Project/carry_table_4_agent_test_undistorted/take_{29..33}/{cam_1,cam_2,cam_3,EgoCam_C,H,L,R}.mp4`.

## Script changes (defaults unchanged; old 2-agent sessions behave as before)
- `handover/fit_timing.py`: argparse; `--ego C,H,L,R` (default `C,H`).
- `handover/segment_takes.py`: `--session_cam` (default H), `--take_cam` (default C), `--session_dark` (absolute luma
  threshold instead of relative), `--take_rel` (relative threshold instead of absolute); covers keyed by the actual cams.
- `handover/undistort_split.py`: FILES knows `EgoCam_L/R`; default camera list = cam_1..3 + every EgoCam_X present in the
  raw dir AND in timing.json (2-agent sessions: C, H as before).

## ASSUMPTIONS for user review
1. Takes = spans between C's black covers inside H's start/end covers (same as 2-agent sessions); L/R never cover.
2. Selected 5 = take_29..33, chosen mainly for sync proximity (end knots), all visually complete; not compared in detail
   against the mid-session takes.
3. Mid-session exo clock = linear interpolation between start and end knots (no anchor in between).
4. Same world (leveled `new_handover/work/T_world_ref.npy`) since the rig/extrinsics are identical; checked by VP below.
5. Who wears which ego camera (C/H/L/R vs the 4 people) is not yet identified (needed before EgoHand / labelling).

## MaMMA prep + level check
- `prep_mamma_rl.py carry_table_4/raw <undist> rl_carry_table_4_agent_test --world new_handover/work/T_world_ref.npy` ->
  `mamma/configs/examples/calib/rl_carry_table_4_agent_test.yaml` (bit-identical cameras to `rl_new_hand_over_test.yaml`),
  capture json with take_29..33, `mamma/data/rl_carry_table_4_agent_test/take_XX/videos/` symlinks.
- `new_handover/tools/vertical_vp.py <undist>/take_XX <calib> 0`: take_29 mean tilt **0.23 deg** (cam_1 0.98, cam_2 0.24,
  cam_3 0.22), take_33 **0.30 deg** (0.99 / 0.34 / 0.24). Level (< 0.5 deg). cam_1 alone reads ~1 deg on both takes (yesterday
  all 3 within 0.3 deg): few vertical segments in cam_1's view; noted, not acted on.
- Note: vertical_vp.py writes its overlays to `new_handover/work/peek/vvp_cam_*.jpg` (hard-coded), so yesterday's overlays
  there are now this session's take_33 ones (copied to `work/peek/vvp_take33_cam_*.jpg`).

## Stage 2b: EgoHand hand detection on C/H/L/R, take_29..33 (2026-11-28)
Work dir `egohand/carry_table_4/` (clips/, bboxes/, out/, takes/, qc/, logs/, configs/ = every script/command used).
Outputs: `egohand/carry_table_4/takes/take_XX/hand_EgoCam_{C,H,L,R}.npz` (exo timeline; `hand_kp_cam` (N,2,25,3) SOMA-25 own-hand
joints in the RAW camera frame, NaN where none kept; `hand_conf` (N,2) L,R; `partner` (N,2); `ego_frames` raw ego frame per exo
frame; `exo_frames`; `frame_offset`; R also `rot180=True`). hand_q / curl are the Inspire mapping (irrelevant here).

### Who wears which camera (from the ego views)
C = black jacket; H = grey-green jacket; L = plaid shirt over cyan, black helmet (brim visible at the image bottom);
**R = brown T-shirt, camera mounted UPSIDE DOWN** (own body/shoes at the image top in every frame).

### What was run
1. Clips: ONE clip per cam spanning take_29 start - 30 .. take_33 end + 30 raw ego frames (2130 frames, ~71 s), not 5 per take:
   one detector/EgoHand/pose run per cam, tracker continuity across takes, +35% frames only; both tools stream in batches so RAM
   is flat. `ffmpeg -vf trim=start_frame=A:end_frame=B,setpts=PTS-STARTPTS` (frame-exact: clip k vs raw A+k-1/A+k/A+k+1 mean abs
   diff 0.6-1.1 vs 4-13 on C/H/L; the `select` filter left a bogus last-frame duration -> 21 fps metadata, not used).
   Raw offsets A in `clips/ranges.json`: C 20680, H 20598, L 20406, R 20547 (clip frame k = raw A + k).
   R: EgoHand chain run on `EgoCam_R_rot180_t29_33.mp4` (hflip+vflip of the clip) with rotated intrinsics (cx' = W-1-cx, cy' = H-1-cy).
2. `run_hand_detector.py` (rtdetr_sparse.yaml) -> EgoHand (saved_bboxes, KB4, --perspective_cropping --no_mesh --no_save_videos
   --postprocessing_qc, bf16, batch 256) -> `person_pose.py --sequential`; each under the shared flock, one at a time
   (`configs/run_cam.sh`, interleaved with MaMMA jobs; no memory problems, >= 22 GB available throughout).
3. `configs/to_takes.sh C=420,H=420,L=250,R=420` with `SELF_BOTTOM=60` -> egohand_to_inspire.py --frame_offset A --only_takes
   take_29..33 --save_kp --own_v0 <per cam> --self_bottom 60 [--rot180 for R].

### Problems found + fixes
- **L and R calibrations (2026-11-25) have a folding KB4 polynomial**: r(theta) peaks at 73 deg (L) / 60 deg (R), r(90 deg) =
  0.24 / -9.0. EgoHand's KB4 unprojection only accepts r < r(90 deg) -> "Cannot undistort this bounding box" on every L box
  (only 164/60 predictions) and every R box. **H's calibration also folds (74.5 deg, r(90) = 0.585 -> pixels > ~512 px from the
  centre rejected; 64 skipped boxes here; it also applied in new_handover).** C is fine (monotone to 86 deg).
  Fix: `configs/refit_kb4.py` refits monotone KB4 coefficients = own model <= 50 deg (max change 0.25 px L / 2.1 px R / 0.17 px H)
  + the C shape (scaled to be continuous) >= 55 deg. Files: `egohand/intrinsics_EgoCam_{L,R,R_rot180}_kb4.json` (refit; originals
  `*_kb4_orig.json`), `egohand/intrinsics_EgoCam_H_mono_kb4.json` (the shared H file is unchanged). After: 0 / 2 / 0 skipped boxes.
- **Stage-1 consequence: `carry_table_4_agent_test_undistorted/take_*/EgoCam_R.mp4` are ALL BLACK** (undistort_split.py's
  `estimateNewCameraMatrixForUndistortRectify` returns K = 0 for R's calibration). L's undistorted video looks fine. Not fixed here
  (fix = monotone coefficients or a fixed new K for R; and R must be rotated 180 deg for any upright use).
- **R upside down**: on the raw clip the detector found almost no own hands; on the rotated clip both own hands every frame.
- **Partner check v1 rejected the wearer's own hands on H**: YOLO detects the wearer's own torso + arms (box at the image bottom,
  shoulders visible, wrists on the own hands) -> H take_31 had 97/99 L/R frames flagged as partner, conf>0.5 only 0.43. And on L
  the partners (seen from above, no head/shoulder keypoints) were NOT "real" persons, so their hands passed as L's left.
  New `--self_bottom PX` (egohand_to_inspire.py): a person whose box reaches within PX of the bottom and shows no face keypoint is
  the wearer and ignored; every other detected person counts. 60 px (L's helmet brim hides the last rows: wearer box ends at y~1048).
  H take_31: 0.43 -> 1.00. R relies on persons.npz computed on the rotated clip (upright, so the same rule).
- own_v0 (wrist row gate, upright view): C/H/R wrists of held hands at v 570-1080 -> default 420 kept. L's helmet view is steeper:
  own right wrist at v 300-700 -> own_v0 250.
- Ad-hoc pitfall (my scripts only, not the pipeline): cv2 4.5.4 `fisheye.projectPoints` returns garbage on a non-contiguous
  strided view (`X[:, :1].reshape(...)`); use np.ascontiguousarray. egohand_to_inspire.py reshapes a fresh array: unaffected.

### Left/right labels: verdict
RT-DETR's L/R labels are CORRECT here (no relabel needed): checked on sheets of all 4 cams (`qc/boxes_raw_*_take31.jpg`, final
`qc/take31_EgoCam_*.jpg`) and numerically: on every frame where both hands are confident, the left wrist is left of the right wrist
in the upright view (100%, all cams/takes; R checked with x negated). Unlike new_handover's palm-up bottle hold, here the hands grip
a long edge at the near side with forearms entering from the bottom-left / bottom-right, so the classifier and the tracker agree
with the image side (0 L-right-of-R box crossings inside the takes on C/H/L). The image-side rule is what I'd use as the general
check/fallback (own left wrist left of own right wrist in the upright view; for an upside-down camera rotate first).

### QC (`qc/qc_table.txt`; conf = hand_conf > 0.5 = own hand kept; lift = middle 50% of the take, no table track yet;
partner = exo frames with a hand flagged partner (dilated +-3))
| cam | take | L | R | both | lift L | lift R | lift both | partner L/R |
|---|---|---|---|---|---|---|---|---|
| C | 29 | 0.93 | 0.99 | 0.91 | 0.85 | 1.00 | 0.85 | 14/0 |
| C | 30 | 0.85 | 0.98 | 0.83 | 0.76 | 1.00 | 0.76 | 20/0 |
| C | 31 | 0.97 | 0.99 | 0.97 | 1.00 | 1.00 | 1.00 | 0/0 |
| C | 32 | 0.93 | 0.94 | 0.92 | 1.00 | 1.00 | 1.00 | 13/0 |
| C | 33 | 0.85 | 0.94 | 0.84 | 1.00 | 1.00 | 1.00 | 41/15 |
| H | 29 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0/0 |
| H | 30 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0/0 |
| H | 31 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0/0 |
| H | 32 | 1.00 | 0.94 | 0.94 | 1.00 | 1.00 | 1.00 | 0/0 |
| H | 33 | 0.95 | 1.00 | 0.95 | 1.00 | 1.00 | 1.00 | 14/0 |
| L | 29 | 0.48 | 0.81 | 0.46 | 0.50 | 0.96 | 0.49 | 92/29 |
| L | 30 | 0.37 | 0.87 | 0.24 | 0.53 | 0.73 | 0.28 | 122/0 |
| L | 31 | 0.20 | 0.95 | 0.20 | 0.39 | 1.00 | 0.39 | 127/8 |
| L | 32 | 0.16 | 0.80 | 0.15 | 0.23 | 1.00 | 0.23 | 148/38 |
| L | 33 | 0.22 | 0.95 | 0.18 | 0.10 | 0.90 | 0.03 | 218/0 |
| R | 29 | 0.78 | 0.87 | 0.78 | 1.00 | 1.00 | 1.00 | 41/24 |
| R | 30 | 0.95 | 0.99 | 0.95 | 1.00 | 1.00 | 1.00 | 0/0 |
| R | 31 | 0.90 | 0.93 | 0.83 | 1.00 | 1.00 | 1.00 | 14/9 |
| R | 32 | 0.90 | 0.86 | 0.86 | 1.00 | 1.00 | 1.00 | 19/28 |
| R | 33 | 0.98 | 0.99 | 0.98 | 1.00 | 1.00 | 1.00 | 7/0 |
Sheets (looked at): `qc/take31_EgoCam_{C,H,L,R}.jpg` (8 frames of take_31 from the final npz, hand_kp_cam projected with the raw
KB4 onto the raw clip; colour = kept, grey = rejected with conf, P = partner). C, H, R: own hands, correct sides, during the whole
hold. R's skeletons land on the brown-shirt hands at the raw image top (right hand on the raw image's left): rot180 back-transform OK.
- **L's LEFT hand is unreliable**: the detector's single "left" box mostly sits on the partner (grey-green, image left) or the far end;
  the wearer's own left hand (near the left table corner) is often visible but not boxed. The partner rule now rejects most of
  them (122-218 frames per take), but of 8 sampled kept L-left frames (`qc/sel_L_confL.jpg`) ~3 are still partner hands at the
  left image edge and 1 a hallucination on the tabletop; ~4 are the own left hand. Treat L-left as unusable unless re-detected
  (e.g. a detector pass that keeps >1 left candidate and picks the one whose forearm reaches the wearer). L right is reliable.
- Take edges: hands moving to/from the edge give occasional confident misfits (C take_31 k750: R skeleton on the table while the
  hand is raised; L take_31 last frame R floating on the top). Lifted windows are clean on C/H/R.
- Under-edge grips: fingers under the top are occluded and EgoHand fills them from its prior (straight fingers along the top in
  the sheets): finger shape during the hold is not measured (as checklist sec. 5 says).

### Script changes (new options only, defaults unchanged)
- `egohand/egohand_to_inspire.py`: `--rot180` (hand_kp_cam rotated back to the raw camera frame, x,y -> -x,-y; stores rot180),
  `--self_bottom PX` (partner check v2, default 0 = old rule).
- New in `egohand/carry_table_4/configs/`: cut_clips.sh, verify_cut.py, run_cam.sh, refit_kb4.py, to_takes.sh, qc_sheet.py (boxes /
  EgoHand / YOLO persons on clip frames), qc_take_sheet.py, qc_select_sheet.py, qc_takes.py, wrist_frames.py.

### ASSUMPTIONS (stage 2b)
6. Camera wearers: C black jacket, H grey-green, L plaid+helmet, R brown shirt (upside-down mount) — by own body in each view.
7. L/R monotone KB4 refit: own calibration trusted to 50 deg, beyond that the old GoPro C lens shape (same model assumed).
   Same for H (session-specific file). Keypoints far off-axis (> 55 deg) in L/R/H carry that assumption.
8. Lift window = middle 50% of each take (no table track).
9. A detected person with box at the image bottom and no face = the wearer (could misclassify a partner standing right in front
   with face hidden; not seen on the sheets).
10. Ego<->exo timing: the takes lie between the sync knots (interpolated exo clock, see stage 1); not re-checked per hand event.

## Orchestrator notes (2026-11-28)
- EgoHand stage 2b reviewed (sheets take31 L/R checked): C/H/R own hands reliable with correct L/R; L left unusable
  (detector boxes partners); R camera mounted upside down (handled with --rot180).
- **For the user:** the 2026-11-25 L/R ego calibrations fold (distortion curve non-monotonic beyond 73° / 60°; H's old one
  at 74.5°) → EgoHand rejected most boxes; refit beyond 50° using C's lens shape (`egohand/carry_table_4/configs/refit_kb4.py`).
  Consequence: stage-1 undistorted `EgoCam_R.mp4` are all black (undistort_split new-K from the folded calib) → redo with the refit.
- Ego views show the wearer's own clothing (C black jacket, H grey-green, L plaid + helmet, R brown shirt) → direct cue
  for the ego↔person association, alongside cover gestures (C, H) and camera-pose geometry.

# Stage 2a: MaMMA (4-person SMPL-X), identities, export, floor — 2026-11-28

Exports: `processing_rl/export/carry_table_4_agent_test/take_{29..33}.npz` (4 bodies, `actor_names` body_0..body_3,
consistent across takes; NOT yet tied to ego cams C/H/L/R). MaMMA tags: `rl` (takes 29-32), `rl_fix` (take_33; the
npz records it in `mamma_tag`). Logs: `work/logs/mamma_take_*.log` (`*_noapp` = first run, `*_v2/_v3` = final reruns).
Checks: `work/idcheck/` (per-take `take_XX_<tag>.json` / `_sheet.jpg` / `_err.npz`, `body_crops_all.jpg`,
`body_crops_time_*.jpg`, mask sheets).

## Who is who (clothing; for the later ego-cam association)
| body | clothing | height (head joint - toes) |
|---|---|---|
| body_0 | woman, dark brown T-shirt, black trousers, black cap | 1.44-1.49 m |
| body_1 | black hooded jacket, blue jeans, cap | 1.48-1.50 m |
| body_2 | dark plaid shirt over teal T-shirt, helmet-style head mount | 1.55-1.58 m |
| body_3 | grey-blue sweater, jeans, beard | 1.56-1.61 m |
Verified by eye on every take (`work/idcheck/body_crops_all.jpg`, time-resolved `body_crops_time_*.jpg`).

## What MaMMA's own masks did (why the pipeline changed)
- `ma_masks` (SAM2 video + YOLO/CLIP cross-camera matching, tag `rl_raw`) failed on 4 people (take_29): cam_1 tracked
  one person twice (IDs 3 and 4) while the 4th is hidden behind the nearest person; cam_2 never masked the woman and its
  3 IDs collapsed onto one person by frame 140. Not repairable by ID relabelling (people missing / duplicated).
- New mask source: `tools/det_masks.py` = per-frame YOLO12x person boxes (conf 0.35, box h >= 120 px) -> SAM2.1-L image
  predictor (box prompt, mask clipped to the box), no tracking (tag `rl_det`). Identity then comes only from the 3D
  repair. Runner: `tools/run_take_det.sh <take>` (ma_cap/masks_only -> det_masks -> repair -> ma_2d/3d/vis).

## 3D ID repair, generalised (`processing/id_repair/repair_mask_ids.py`, 2-person path unchanged)
- `--n_people 4`: init = triangulate every cross-camera instance tuple (one instance per cam, or missing in at most one
  cam), cost = centroid-ray residual + spread of the instances' floor points (feet ray hits z=0) + penalties; pick 4
  disjoint tuples (branch and bound). Centroid rays alone gave a ghost person (near-horizontal views: any two rays
  nearly intersect). Ambiguity test per track pair instead of per camera.
- `--videos` (appearance 2nd pass): HSV histograms of upper/lower mask halves; per-(cam, track) models from pass-1
  assignments within +-25 frames of the init frame; cost += 1.0 m x Hellinger distance; a lost track can re-acquire a
  far instance that clearly matches its clothing (`--app_ok`, `--app_margin`) and may then jump if >= 2 views agree.
  Needed for take_33: without it the 3D tracks swapped people during the turn (track 1 = hoodie -> plaid -> grey) and the
  woman's track got lost (fitted bodies 1.83/1.85 m tall, feet 34 cm below the floor). take_33 uses
  `--app_ok 0.35 --app_margin 0.1` (default 0.25/0.15 still lost the woman for ~30 frames); takes 29-32 use the defaults
  (the appearance pass changed 0-30 assignments there).
- Area filter `--area_xy 2.5` (cameras sit at ~2.6-2.8 m from the origin).

## Identity checks per camera
- `tools/id_check.py`: median px distance between each camera's ma_2d slot landmarks and every fitted body's 512
  landmarks (verts_512 @ pred_vertices) projected into that camera -> swap (another body closer by 15 px) / bad
  (> 40 px) runs. Validated on carry_table_test take_05: flags the known cam_2 swap (frames 0-148) in `rl` and not in
  `rl_fix`. The landmarks are side-specific, so a front/back flipped body also shows as large error.
- Final result: no persistent swap or front/back flip in any camera of any take. Per-cam/slot median errors 2-8 px.
  Isolated flags only (1-12 frames, at occlusions), except take_33 where cam_1 mis-masked 3-frame bits during the turn
  -> `tools/drop_slots.py` zeroed the visibilities of the 41 flagged slot-frames (31 in cam_1, 0 in cam_2, 5+5 in
  cam_3 incl. cam_1 slot 3 frames 40-61 where body_3 is cut by the image border) and ma_3d/vis were re-run as `rl_fix`.
- `handover/repair_2d_ids.py` generalised to N slots (Hungarian + sliding-window mode; B == 2 unchanged). With 4 people
  it is weak: the two reference cams see few common landmarks per person (cam_1 / cam_3 face each other), so most
  person predictions are unknown. Made conservative (unknown pair = --max_px, a slot whose own person is unknown stays);
  with that it reports 0 swapped frames on all 15 take/camera pairs (consistent with id_check), but a synthetic
  slot 0<->3 swap in take_31 cam_2 was NOT detected -> don't rely on it for 4-person takes; use id_check.py.
- Bystanders: none entered the pipeline. The person seated at a desk behind the rig (cam_1 background, stage-1 still)
  is not detected at box h >= 120 px; spot-checked unassigned detections (take_29/33, cam_1/cam_3) are all
  actors dropped as ambiguous at occlusions. The 2.5 m area filter would exclude anyone outside the rig.

## Per take
| take | MaMMA tag | MaMMA body -> body_0..3 | match cost per body (next best >=) | frames seen by < 2 cams (body_0..3) | notes |
|---|---|---|---|---|---|
| take_29 | rl | 0,1,2,3 (reference) | - | 0 / 0 / 84 / 0 | body_2 hidden behind body_3 in cam_1 the whole take; ~frames 100-120 seen by 0-1 cams (raw pelvis jump 22 cm, 8 cm smoothed) |
| take_30 | rl | 0,3,1,2 | 1.51 0.64 1.24 1.26 (5.4) | 0 / 35 / 58 / 21 | body_1 raw jump 25 cm (occlusion) |
| take_31 | rl | 0,2,3,1 | 1.94 1.75 1.89 1.59 (5.0) | 0 / 5 / 0 / 30 | betas-only matching would swap body_2/3; role term decided, checked by eye |
| take_32 | rl | 1,3,0,2 | 1.38 1.32 2.05 1.16 (5.2) | 0 / 14 / 0 / 1 | betas-only would swap body_2/3 (as take_31); body_0 lowest foot p5 -7 cm |
| take_33 | rl_fix | 0,1,2,3 | 1.80 1.44 1.09 0.90 (4.9) | 12 / 2 / 86 / 0 | turn (frames ~165-200) heavily occluded; body_0 raw jump 18 cm |
- Cross-take matching (`export_take_rl.py --n_people 4 --ref_take take_29`): Hungarian on cost = |betas - betas_ref| / 3
  + |role - role_ref| / 0.3, role = pelvis xy over the first second in the group frame (centroid + major axis of the 4
  positions), best of the 4 axis-sign flips. Stored per npz: `mamma_body_ids`, `match_cost` [ref slot, MaMMA body],
  `match_info` (flip, betas-only order). All matches confirmed visually.
- New npz keys: `n_views` (4, N) = exo cams with >= 50 visible landmarks of that body; < 2 means monocular (depth and pose
  unreliable). body_2 (plaid) is the most occluded person (84-86 monocular frames in takes 29 and 33).

## Floor check (checklist section 3), NOT acted on
- Checklist lowest-foot plane per take: take_29 0.86 deg, take_30 2.38, take_31 1.41, take_32 1.29, take_33 2.25;
  pooled 0.99 deg (residual 1.5 cm). Restricted to frames where the body is seen by all 3 cams: 0.99 / 0.86 / 0.80 /
  2.36 / 1.00 deg, pooled 1.27 deg.
- These are not a consistent tilt: the fitted gradient changes direction between takes (dz/dx -0.016 in take_29, +0.015
  in take_32; dz/dy -0.008 .. +0.041), and the lower envelope (20th percentile of the lowest foot) binned along x
  (-1.3..+1.8 m) and y (-2.1..-0.4 m) is flat within +-1 cm (x: -0.2 -0.6 -0.1 -0.5 +0.1 -0.9 cm; y: -0.2 -0.8 -1.2 -0.3
  -0.3 +0.3 cm), i.e. < 0.4 deg. The per-take planes are pulled by single-view/occluded foot outliers (p5 down to -7 /
  -8.5 cm). Consistent with the vertical-VP level (0.23-0.30 deg). World not changed.
- Per-person lowest-foot median +0.0 .. +1.5 cm on all takes (p5 between -8.5 and +0.2 cm; the low p5 values belong to
  occluded stretches).

## Script changes (defaults unchanged for 2-person sessions; originals in `work/orig_scripts/`)
- `processing/id_repair/repair_mask_ids.py`: N-person init (floor-point tuples), per-pair ambiguity, `--videos/--w_app/
  --app_win/--app_ok/--app_margin` appearance pass with lost-track recovery.
- `handover/run_take_rl.sh`: 5th arg n_people (default 2).
- `handover/export_take_rl.py`: `--n_people`, `--neutral_ids`, `--order`; neutral export with cross-take matching,
  `n_views`, `mamma_tag`.
- `handover/repair_2d_ids.py`: N slots, `--frames`, `perms` in its json.
- New tools in `carry_table_4/tools/`: det_masks.py, run_take_det.sh, id_check.py, drop_slots.py, mask_sheet.py,
  track_crops.py, body_crops.py, floor_check.py, check_export.sh.

## ASSUMPTIONS (stage 2a)
1. Exactly 4 people inside |x|,|y| < 2.5 m in every selected take; anyone else is a bystander.
2. Per-frame YOLO+SAM2 masks are good enough for ma_2d (they replace MaMMA's SAM2 video masks; not compared on a
   2-person take).
3. Clothing does not change within the session (appearance models, cross-take checks).
4. Cross-take identity = the automatic match (body shape + role in the group), confirmed by eye on clothing; betas alone
   are NOT reliable here (plaid vs grey similar build).
5. Stretches with `n_views` < 2 are kept in the export as MaMMA fitted them (smoothed), not interpolated or flagged
   beyond `n_views`; downstream should treat them as low confidence.
6. The floor plane disagreement (up to 2.4 deg per take) is fitting noise, not world tilt (see floor check).
7. take_33 alone uses looser appearance-recovery thresholds and the drop_slots `rl_fix` step.
- MaMMA stage 2a reviewed (`work/idcheck/body_crops_all.jpg` checked: body_0 brown T-shirt woman, body_1 black hooded jacket,
  body_2 plaid + teal T-shirt + helmet mount, body_3 grey-blue sweater — consistent across takes 29-33). MaMMA's own mask
  tracking failed with 4 people → per-frame YOLO12x + SAM2 masks + N-person 3D ID repair.
- **Orchestrator's prior (withheld from the association agent to keep cues independent):** by self-appearance in the ego
  views, C ↔ body_1 (black jacket), H ↔ body_3 (grey sweater), L ↔ body_2 (plaid + helmet), R ↔ body_0 (brown shirt).
  The association study must confirm/refute this with geometry and cover gestures.

# Ego camera <-> 3D person association (assoc/) — 2026-11-28
Code: `carry_table_4/assoc/` (`assoc.py <session.json> [--run geometry cover appearance handmotion]` -> `assignment.json`;
`evidence.py <session.json>` -> `evidence/*.jpg`). Everything session-specific is in `session_carry_table_4.json` (paths,
takes, cover cams, ego clip offsets, upright intrinsics, R rot180 clip). Caches in `assoc/cache/`. No pipeline output modified.

## Result: EgoCam_C = body_1, EgoCam_H = body_3, EgoCam_L = body_2, EgoCam_R = body_0
(matches the clothing read by eye in stage 2a/2b: C black hoodie, H grey-blue, L plaid + helmet, R brown T-shirt woman)

| cue | C | H | L | R | notes |
|---|---|---|---|---|---|
| geometry (primary) | body_1 | body_3 | body_2 | body_0 | every take on its own gives the same assignment; bootstrap 100 % |
| cover gesture | body_1 | body_3 | - | - | C: median wrist-head 0.32 m vs >= 0.66 m for the others; H: 0.15 m vs >= 0.51 m |
| own-hand motion | body_1 (r .41) | body_3 (r .67) | body_0 (r .49; body_2 .09) | body_0 (r .84) | Hungarian -> same as geometry |
| self-appearance (relative Lab) | body_2 | body_3 | body_1 | body_0 | weak: C/L swapped (L's ROI is the black helmet brim) |

Geometry session cost (rows C,H,L,R; cols body_0..3; 0 = all detected keypoints explained):
C .69 **.48** .58 .84 / H .48 .50 .52 **.37** / L .68 .63 **.62** .72 / R **.25** .49 .50 .34.
Frame wins (which hypothesis explains a 4 Hz frame best): C 39/**94**/31/3, H 29/26/6/**114**, L 22/53/**93**/7, R **141**/3/6/25.
Joint margin to the runner-up assignment 0.115 (runner-up = C and L swapped); H/R margin 0.206. Per take margins C/L 0.07-0.17,
H/R 0.07-0.32, all 5 takes agree. Block bootstrap (2 s blocks within takes, 1000x): 100 % per camera and jointly.

## Method
1. Geometry (`cue_geometry.py`): per 4 Hz sample and ego cam, YOLO-pose people (EgoHand's `persons.npz`, upright view) ->
   KB4 rays (refit intrinsics; R on the rot180 clip with the rot180 intrinsics). Hypothesis "worn by body_k": camera centre =
   SMPL-X head joint + torso-frame offset (grid fwd/up 0-0.2 m, chosen per camera/hypothesis over the session), rotation FREE
   per frame, solved in closed form (Kabsch on unit vectors) from seeds (one or two detection<->body pairs), Hungarian matching
   detections <-> bodies (the wearer's own limbs included, joints < 0.35 m from the camera excluded), refit x2. Frame cost =
   truncated angular error per detected keypoint (tolerance sqrt(8 deg^2 + (0.12 m / distance)^2)) + 0.5 per upper-body joint
   of a body that should be in view but explains no detection, + reject rotations with roll > 40 deg or looking up. All
   hypotheses are scored on the same detections. Session/take matrices = mean frame cost; Hungarian over 4x4.
2. Cover (`cue_cover.py`): cover intervals from takes.json; only the 1.5 s of each cover adjacent to a processed take
   (identity = Hungarian of exo YOLO torso keypoints to that take's boundary-frame SMPL-X projected). YOLO on RAW exo frames,
   keypoints undistorted with the fisheye npz to the MaMMA pinhole calib; head (face kps) and wrists triangulated (>= 2 cams).
   9 C windows (around takes 29-33) + H's end cover right after take_33.
3. Appearance (`cue_appearance.py`): ego ROI = bottom-centre (rows 90-100 %, cols 40-60 %) vs exo upper-torso crops of
   unoccluded bodies; gray-world balanced; relative colour (median Lab z-scored within each domain), plus HSV-hist and CLIP
   (ViT-B/32 laion2b, offline) reported. CLIP and HSV hist are unusable here (Hungarian margins ~0.01).
4. Hand motion (`cue_handmotion.py`): |own wrist| in the camera frame (EgoHand hand_kp_cam) vs |wrist - head| of each body,
   demeaned per take, Pearson r (rotation-invariant). L's left hand skipped (unreliable).

## Evidence (looked at): `assoc/evidence/`
- `geometry_EgoCam_X.jpg`: 5 rows (one per take): chosen wearer | runner-up | chosen body's exo crop. C: under body_1 the own
  forearm skeleton (thin blue) lies on C's black sleeves and body_0 on the left partner; under body_2 the own limbs miss and the
  left partner gets body_3. L: under body_2 the grey-sweater partner on the left gets body_3 (correct clothing); under body_1
  it gets body_2 (plaid) - wrong. The take_32 C row shows C's own hand rising to cover the lens at the take end.
- `cover_EgoCam_C.jpg`: body_1 hand at the cap/camera at take_30/33 starts (0.43 / 0.21 m) while C is black; take_31-end
  window crop of body_1 shows body_2 (people moved after the take: boundary-frame identity fails) -> that window is uninformative.
  `cover_EgoCam_H.jpg`: body_3 0.16 m (and visible saluting-to-head in the background of body_0's crop).
- `appearance_crops.jpg`: exo torsos are backlit/dark (brown vs black indistinguishable), L's ROI is the helmet brim.

## Failure modes / caveats
- Geometry: the 4 people stand in a diamond (body_0/body_3 at the ends, body_1/body_2 facing each other across the table), so
  hypotheses related by the formation's point symmetry (C<->L, H<->R) give similar views; only body size/positions and the
  wearer's own limbs separate them -> those are the smallest margins (C/L 0.115). The cover and hand-motion cues break the C/L
  symmetry independently (C=body_1).
- Offset grid matters: a wider grid (fwd up to 0.3 m, up -0.1 m; implausible for a forehead/helmet mount) lets wrong hypotheses
  absorb their error: C/L margin 0.115 -> 0.031, take_31 flips, joint bootstrap 94 % (cache `geometry_frames_widegrid.npz`).
  Kept the physical 0-0.2 m grid.
- YOLO self-detections are noisy (L: helmet), partners are seen from above (few keypoints); many frames are uninformative
  (cost ~0.6 for every hypothesis): the decision comes from aggregation.
- Ego<->exo timing interpolated between the sync knots (+-200 ms bound); not refined per camera.
- Cover cue only where a cover touches a processed take (SMPL-X anchor); H's start cover (before take_01) is not used.

## Scaling
- Geometry needs only SMPL-X + ego YOLO + timing + intrinsics: works for every camera, no protocol needed; cost ~2.5 min CPU for
  5 takes x 4 cams at 4 Hz. Hand motion needs EgoHand outputs only. Cover requires a cover protocol and exo frames near takes.
- For sessions without cover gestures: geometry + hand motion; if a symmetric formation leaves a pair close, add more takes
  (formations change) or use the wearer's own limbs more strongly (e.g. EgoHand 3D wrists in the camera frame as an extra
  3D-3D constraint in the rotation fit - not done here to keep cues independent).

## ASSUMPTIONS (assoc)
1. Camera = SMPL-X head joint + constant (per camera) forward/up offset in 0-0.2 m, torso frame (head locked in MaMMA).
2. Head-mounted camera roll < 40 deg and never looking up (upright view; R rotated 180 first).
3. Cover windows: identity from the adjacent take's boundary frame (people move little in 1.5 s; failed once, take_31 end).
4. Final = geometry assignment; other cues reported as agreement only.
- **Association result (assoc/assignment.json): C = body_1, H = body_3, L = body_2, R = body_0.** Geometry cue alone gives it on
  each of the 5 takes (100% block-bootstrap); cover gesture (C: body_1 wrist-head 0.32 m vs ≥ 0.66; H: body_3 0.15 vs ≥ 0.51)
  and own-hand motion agree; colour appearance weak (backlit exo, swaps C/L). Smallest margin C↔L (0.115; formation symmetry).
  Orchestrator checked `assoc/evidence/geometry_EgoCam_C.jpg` and `cover_EgoCam_C.jpg` (body_1's hand at the cap at
  take_30/33 starts; the take_31-end window mis-identifies people, as the agent flagged).
  Caveat: the association agent could read the orchestrator's clothing prior in this file; its numeric cues were computed
  independently (its colour cue even disagrees on C/L).
