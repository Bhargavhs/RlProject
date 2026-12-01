# new_hand_over_test → SuperMimic (Dex3) — working notes (session 2026-11-26)

## >>> FOR REVIEW (user back 11am PST) <<<
**Candidate reference: v4** `supermimic_vibed/.worktrees/hoi/data/handover_dex3_new_t05_v4/` (a0 = C, a1 = H; take_05).
Renders: `hoi/results/handover_dex3_new_t05_v4/ref_v4_side.mp4`, `ref_v4_otherside.mp4`, stills `stills/sheet_{A,B,C}.png`.
Command: `hoi/data/handover_dex3_new_t05_v4_cmd.txt` (run in the `supermimic` container, SM_HAND=dex3). Nothing committed; no training started.
- Quality: grasp contacts (3 pads ≤ 5 mm + opposition) C 90% / H 65% of hold frames (H thumb p90 7.2 mm); penetration ≤ 0.3 mm
  (native audit: 1 frame 2.4 mm at C's grasp onset); handover hands rigid to 0.1 mm; bottle rests exactly on the table at
  pick/place; object acc ≤ 5.0 m/s²; feet ±0.6 cm; loader 9/9.
- Known small misses: C reach up to 0.961 (57 frames > 0.93, carry); H wrist yaw 0.806 / waist 0.81 on ≤ 10 frames;
  tilt over its tapered budget by ≤ 0.6° on 3 frames; H thumb opens ~14 mm in the last 0.3 s before release (bottle
  ~2 cm above the table; cause not found); C middle finger 26 mm off on one carry block.
- **Decisions for you:** (1) assumption 20 — hold closures are SYNTHESIZED, not EgoHand (EgoHand-initialized holds lost
  contact: C 0.90→0.14, H 0.65→0.16; synthesized grasp is ~0.45 rad from the EgoHand shape, mostly the thumb).
  (2) assumption 15 — the bottle reference deviates ≤ 3.5 cm / 12° from the human path during holds (zero at rest).
  (3) assumption 22 — H releases 0.3 s after touchdown. (4) OK to train on v4? (5) commit the hoi changes?
- Full assumptions list: bottom of this file (1-22). TODOs: re-leveling reproducibility; demonstrator protocol (C's hand
  in view; H release before take end); checklist §5 EgoHand lessons; FEATS.md entry; root-owned debug dirs to delete
  (`hoi/data/_v2_*`, `_v3_*`, `_v4_*`, `handover_dex3_new_t05_{dbg*,wn*,xy070}`, `_inspire_check_*`, `_dex3_debug`).

Goal (user): process ONE take of `RL_Project/new_hand_over_test` through to a SuperMimic reference; two G1s with
**Dex3-1** hands; fingers from the **EgoHand prior** (synthesized grasp only where EgoHand is unreliable).
Checklist followed: `processing_rl/PROCESSING_CHECKLIST.md`.

## Layout
- Raw: symlinks in `new_handover/raw/` (`Ego_Cam_X.MP4` linked as `EgoCam_X.MP4` for the pipeline scripts).
- Work: `new_handover/work/` (timing, takes, logs, peek/ images, calib fixes). Tools written here: `new_handover/tools/`.
- Undistorted take: `RL_Project/new_hand_over_test_undistorted/take_05/`. MaMMA dataset `rl_new_hand_over_test`.
- Export: `processing_rl/export/new_hand_over_test/take_05.npz` (from out-tag **rl_lv**, the leveled world).
- Bottle track: `object_track/new_hand_over_test/take_05/` (env `RL_SESSION=new_hand_over_test RL_OBJECT=olive`).

## Facts learned
- **Table = the long ROLLING folding table** (`object_scans/rolling_table`, `RL_TABLE=rolling`). I read the user's "the previous table"
  as the pedestal table, but the silhouette fit says rolling: IoU 0.66/0.68/0.63 (2 px tol ~0.72) vs pedestal 0.44/0.46/0.39,
  and the pedestal model covers < half the visible top (agent A, overlays `take_05/table_fit{,_pedestal}.jpg`). Pose x 0.036
  y -0.672 yaw 29.4 deg, dh -0.018, top z 0.707. **User confirmed rolling (2026-11-26).**
- Videos: exo 21104 frames each (frame-locked), stamped 30 fps; real ~23.69 fps. Ego C/H 29.97 fps, ~887 s.
- **Sync**: BitCode shown at start and end; `bitcode-align --window 150` (start/end windows only) is ~5x faster than
  `--window 0`. Exo clock: piecewise knots at frames 763-1789 and 19525-20412 (±29 ms); the middle of the session is
  interpolated between knots (single line ±149 ms), so takes near the start/end have the best ego↔exo sync.
- **Takes**: 60 (C black-covers between takes; H covers at session start/end). ~6-10 s each, all the same script:
  C (dark jacket) picks the bottle off the table right-handed (upper half), hands it to H (blue), H sets it down.
  No regrasp sliding (unlike hand_over_test take_03). take_04: H reaches across early. **Chosen: take_05**
  (exo 4024-4279, 255 frames, 10.8 s; complete pick → handover → put-down).
- **Floor / world (big one)**: `fit_floor.py` (feet→head up) left the world **7.48° tilted**. Evidence: vertical
  vanishing point of truss posts / door frames (`tools/vertical_vp.py`) — all 3 cams agree within 0.3°; predicts the
  6.5 cm C-vs-H sole gap seen in the export. BA extrinsics refinement (`processing/extrinsics_refine`, now with
  `--img_w/--img_h`) only moved cams ≤0.66° (reproj 1.61→1.38 px): extrinsics are consistent; the error was the
  world up. Fix: rotate T_world_ref so the VP up = +z (`work/T_level_fix.npy`; old in `T_world_ref_fitfloor.npy`),
  rewrite calib, rerun MaMMA 3D only (masks + ma_2d copied to out-tag `rl_lv`). After: residual 0.08° (VP, another
  frame); soles C +0.4 cm / H +2.6 cm. The feet-only plane still reads 2.9° but is ill-conditioned (two standing
  clusters, 1.6 m apart) — don't use it alone when people don't walk.
  - Likely the same issue in earlier sessions (hand_over_test 2.3°, carry_table_test 4.4° by feet planes).
- **Bottle (olive)**: near-black body → colour masks useless (dark jacket/jeans). Stage 0 now `detect_bottle.py
  --det yolo` (YOLO-World 'bottle', `processing/object_mesh/yolov8x-worldv2.pt`), SAM2 keyframes from detector boxes
  (`bottle_sam2.py --prompts det`), then the usual `track_bottle --masks sam2` + `refine_bottle`. Object constants
  (mesh, radius 3.6 cm, half-length 12.5 cm, table top / footprint) now come from `bt_common` (`RL_OBJECT`, `RL_TABLE`).
  - take_05: IoU on visible frames 0.82 / 0.87 / 0.89 (cam_2's plain mean 0.41 is because the bottle is fully behind
    H's back from f136: not a SAM2 failure). accel p95 1.4 m/s^2, jitter 0.5 mm. Start rest snapped onto the top (0.0 cm).
    H lowers the bottle ~f165, hovers 5-10 cm above the top until ~f230, sets it down ~f235, hand on it to the last
    frame (opens at f254) → no final rest segment; base 2.3 cm above the top at 240-254 (unsnapped). Holders: rest 0-42, C 42-97, both 97-121, H 121-255. Palm-surface median 0.9 cm.
- Dex3 geometry (wrist-yaw frame, q=0): fingers along +x (tips x≈0.21), index +z / middle −z (±2.8 cm), palm
  centre x≈0.085, thumb sticks out along the palm normal (left −y, right +y) to ~10 cm. Natural bottle grasp: axis
  along wrist z, centre ≈ palm + normal·(r + gap); fingers wrap the +x side, thumb the −x side.
- hoi tools run in the docker container `supermimic` (`docker exec -w /workspace/supermimic/.worktrees/hoi
  supermimic ...`); processing_rl data is not mounted there → copy under `data/<ref>/raw/`.

## TODO
- [ ] **Make re-leveling reproducible** (user): fold the vertical-VP world-up into `fit_floor.py` / prep (a flag or a
      step in the README), instead of the ad-hoc `T_level_fix.npy` script. Re-check the other new-rig sessions with it.
- [x] Bottle + table (agent A). Render: `processing_rl/renders/new_hand_over_test/take_05_bottle_track.mp4`.
- [x] Table model confirmed by the user: rolling.
- [ ] The take ends while H still holds the set-down bottle: maybe extend the take end a little (next C cover at display 155.9 s).
- [ ] EgoHand on take_05 (clips cut: `egohand/new_handover/clips/`, ranges.json = raw ego frame offsets).
- [ ] Dex3 handover retarget (body + bottle-relative grasp + EgoHand finger prior), audit, render for review.

## Existing Dex3 code (checked 2026-11-26, user asked)
- hoi `tools/retarget_table.py` (SM_HAND=dex3: stage 2 arms + fingers vs object with HandGeom spheres, `--ego_q` prior,
  wrist range), `tools/egohand_to_dex3.py`, hand-generic `inspire_edge_grasp.py` (edge clamp only),
  `audit_reference_collisions.py` / `replay_hold_test.py` (Dex3 + table aware).
- Bottle handover path is Inspire-only: `retarget_handover.py` (forces SM_HAND=inspire, Inspire `grasp_table.json`),
  `refine_hands_imesh.py`, `render_handover.py`, `object_hold_adjust.py`, `ego_grasp_transfer.py` default to Inspire.
- `multi-robo/rax/services/cohub` has a scripted Dex3 robot handover benchmark (bottle r 3.7 cm) — not human retargeting.
- Plan: extend `retarget_handover.py --hand dex3` with retarget_table's Dex3 stage 2 (cylinder SDF), not a new tool.

## Subagents running (orchestrated)
- A: bottle cam_2 masks + table pose + refine + overlay render.
- B: EgoHand on take_05 clips → hand_EgoCam_{C,H}.npz → egohand_to_dex3 (camera-frame keypoints).
- C: retarget_handover --hand dex3 (stage 2 port), audit, render; reruns once A/B outputs land.

## EgoHand → Dex3 prior (agent B, done)
- Outputs: `egohand/new_handover/takes/take_05/hand_EgoCam_{C,H}.npz` (+ `hand_kp_cam`), hoi
  `data/ego_dex3/new_handover/take_05_{C,H}.npz`. QC sheet `egohand/new_handover/qc/take05_sheet.jpg` (checked: own hands,
  wraps with thumb opposition).
- Reliability: **H right** reliable the whole hold (conf>0.5 97% of k97-254, digit err 10-19 deg); **C right** only k42-71
  (then the hand leaves C's view); C left / H left never hold.
- Lessons (for checklist §5):
  1. RT-DETR labels a palm-up right hand holding the bottle as LEFT (with or without its tracker) → EgoHand fits the wrong
     hand model. Fixed per take by position (`egohand/new_handover/configs/relabel_boxes.py`, hand-tuned to take_05).
  2. The own-hand image-row gate (`--own_v0 420`) rejects outstretched holding arms (wrists at v 110-400) → `--own_v0 -150`
     (off), relying on the box fix + YOLO partner check.
  3. Clips cut with ffmpeg `select` keep original timestamps → OpenCV seeking fails past ~f100-150; `person_pose.py --sequential`.
  4. Two EgoHand jobs at once OOM the 30 GB host: run sequentially.
- New options (defaults unchanged): `egohand_to_inspire.py --frame_offset --only_takes --save_kp`, `person_pose.py
  --sequential`, `egohand_to_dex3.py --kp_file_pattern --kp_key`.

## User decisions (2026-11-26)
- Table = rolling folding table (confirmed).
- C's right hand after k71 (out of C's ego view): hold the last confident EgoHand pose as the synthesized grasp (user: reasonable).
- Roles: C gives (picks up right-handed), H receives and sets down (same as hand_over_test).
- User offline until 11am PST; Fable may be consulted for decisions; keep the assumptions list below current.

## TODO (capture protocol, for the demonstrators)
- [ ] Ask C to keep the holding hand inside C's ego view during the hold/handover (C's hand left the view k72-121).
- [ ] Ask H to release the bottle before the take ends (H's hand stayed on it to the last frame).

## ASSUMPTIONS for user review (running list)
1. take_05 chosen as the single take (clean pick → handover → put-down; near the start sync, so ego↔exo timing is
   tight). Takes 2, 3 also looked clean; take_04 rejected (H reaches across early). Not screened: takes 6-60 in detail.
2. World up = vertical vanishing point (truss posts / door frames, 3 cams agree < 0.3 deg), NOT fit_floor's people-based
   up (7.48 deg off). Floor height = mean of C/H lowest-sole p20 after rotation. BA-refined extrinsics NOT adopted
   (only ≤0.66 deg change, 1.6→1.4 px).
3. Residual C/H foot-height difference (~2 cm) treated as per-person MaMMA bias, not tilt.
4. C = MaMMA body 0 by the export's cover check (wrist-to-head), confirmed by who picks the bottle (dark jacket).
5. Bottle: olive mesh r 3.6 cm, h 25 cm; spin about its axis unobservable (kept continuous). Base snapped onto the table at
   the start rest only; H's set-down (base 2.3 cm above the top at f240-254, still held) — retarget may snap it from ~f235.
6. Table: rolling model fitted static over the take (x, y, yaw, dh = -1.8 cm absorbing a small floor error).
7. EgoHand: per-take left/right box relabel by image position (hand-tuned to take_05); own-hand row gate disabled.
8. Ego↔exo sync: exo clock interpolated between the start-sync knots; take_05 lies just after them (exo 4024-4279 vs
   knots to 1789 and from 19525) — error expected well under the ±149 ms single-line residual, not measured directly.
9. C right fingers k72-121 = last confident EgoHand pose (~k71) (user-approved). Left hands of both = open hand.

## Dex3 retarget v1 (agent C, 2026-11-26) — `hoi/data/handover_dex3_new_t05/`, renders `hoi/results/handover_dex3_new_t05/`
- `retarget_handover.py --hand dex3` (+ `tools/handover_dex3_stage2.py`, `dex3_bottle_grasp.py`, config
  `handover_new_take05.json`); Inspire path verified bit-identical on take_03. Rolling table as chains of oriented boxes.
- Good: pickup (wrap, opposition ~165°), handover (C high +4.6 cm / H low −5.4 cm, no overlap), H's later hold; feet
  within ±0.6 cm; no robot-robot penetration; loader OK. ~80% of hold frames with 3 contacts ≤ 5 mm.
- **Failures (verified in stills):** C right 50 Hz f163-202 (carry, hand rides over the rim, C at 97-98% reach);
  H right f324-343 (lowering toward the table, hand slides to the bottle bottom; low grasp height + table).
  H wrist yaw 0.85 of range on 32 frames.
- Next: consulted Fable on the fix (object path follows the robot hand during single holds vs stronger anchors / grasp height).

ASSUMPTIONS (cont., from agent C — see its report for all weights):
10. Scales: leg ratio C 0.858 / H 0.803 (mean 0.831); layout xy 0.75 (0.70 gave no reach gain); bottle and table scaled
    by 0.831 (bottle r 3.0 cm, h 20.8 cm; top 0.587 m); bottle mass 0.5 kg.
11. Grasp = synthesized Dex3 power-grasp frame at the human's median grasp height per hold (clamped 5 cm from the ends).
12. Hold windows from tracker labels + palm < 2 cm; C's hold starts 0.5 s before the lift; 20-frame blends; 51-frame overlap.
13. Set-down: bottle base blended onto the top from src f235 where within 5 cm (40 frames).
14. Ego prior weight 1.0 outside holds, 0.1 inside; hand_conf = max(ego conf, hold weight); filled frames conf 1.
    (C-right fill counted 106/232 hold frames as confident — more than k42-71; unchecked.)
- Checked: C-right EgoHand confident frames inside C's hold are only k42-71 (others k124-162, 242-250 are after release) → fill OK.
- **Fable (2026-11-26) recommendation, adopted for v2:** failures are feasibility (reach 97-98%, wrist 85%), not weighting.
  The bottle reference follows the robot hand during holds via a fixed in-hand transform (synthesized Dex3 grasp) + a smooth
  object offset within a budget (≤ 3-4 cm, ≤ 10-15° tilt), zero at table rest (blend 0.2-0.3 s after lift-off / before
  touchdown), shared offset over the handover overlap with both arms solved jointly; reach ≤ 93%, wrist ≤ 80%. H grasp
  height chosen to clear the table at set-down (≥ 1.5 cm). Risk: the free object drifts to buy arm comfort → hard budget.

ASSUMPTIONS (cont.):
15. **The reference bottle path may deviate from the human's (≤ 3-4 cm, ≤ 10-15°) during holds** so the robots' hands can
    hold it feasibly (Fable-recommended; the human path is itself cm-accurate). Zero deviation at table rest.
16. H's grasp height moved up from the human's (−8.2 cm → table-clearing height) for the set-down.

## Dex3 retarget v2 (`--obj_offset 1`, `data/handover_dex3_new_t05_v2`, renders `results/handover_dex3_new_t05_v2/`)
- Both v1 failure windows fixed (verified stills 3.6 s / 6.7 s). Handover relative hand transform std 0.12 mm. Bottle rests
  exactly at pick/place; offset ≤ 3.5 cm (1 frame +1.2 mm), tilt ≤ 11.8°. Penetration ≤ 0.3 mm; native audit 1 frame 2.3 mm.
- Open → v3: object acc spike 19 m/s² at f275 (offset-induced); H wrist yaw 0.889 (44 frames > 80%); H waist roll/pitch at
  limits; H thumb 13-15 mm off at the set-down; C reach 0.958 in the carry (offset at budget); in-hold EgoHand prior dropped
  (it cost C contacts 0.88 → 0.69) → v3 tries EgoHand-initialized hold closures instead of a prior term.
- Checked: robot pelvis 0.78-0.79 m, knees 0.2-0.3 rad = normal G1 standing (the "seated" look in wide shots is the camera).

ASSUMPTIONS (cont., v2):
17. Hand-bottle relation per hold = one rigid in-hand transform (synthesized Dex3 grasp frame, free azimuth); grasp heights
    planned: H −4.5 cm (lowest that clears the table by 1.5 cm at set-down; human −5.4 scaled), C +4.8 cm (bands apart).
18. Touchdown taken at src f235 (50 Hz f496); pick position = median of rest frames.
19. Offset budget 3.5 cm / 12°, knots 0.1 s, blend 0.25 s; reach margin 93% of a 0.489 m straight arm; waist joints free in stage 2 (≤ 0.18 rad).

## Dex3 retarget v3 (`data/handover_dex3_new_t05_v3`, renders `results/handover_dex3_new_t05_v3/`)
- B-spline offset + acc cap removed the 19 m/s² spike (cause: linear knots = velocity steps when C's tie faded out);
  H wrist yaw 0.889 → 0.800; waist inside 80% (H 0.803 max). C 3-contact share 0.90, H 0.65 (H thumb at set-down).
- Remaining: object acc 7.65 m/s² at touchdown (offset blending out near budget); H thumb opens after touchdown (driver not
  found; coincides with the offset blend-out and the bottle settling); C reach 0.959 (58 frames > 0.93).
- **For the user — EgoHand vs synthesized hold closure** (`results/handover_dex3_new_t05_v3/ego_distance_*.txt`):
  EgoHand-initialized holds collapsed contacts (C 0.90 → 0.14, H 0.65 → 0.16; pads 9-18 mm off, hand-bottle tie 12-16 mm)
  because the EgoHand-mapped thumb (thumb_1 more flexed, thumb_2 straighter) doesn't close on the Dex3 grasp frame.
  The synthesized closures stay 0.43-0.54 rad (mean |Δq|) from the EgoHand shape, mostly the thumb (thumb_1 0.77-0.96,
  thumb_0 0.48-0.66 rad); index/middle within 0.14-0.54 rad. EgoHand is used as the approach/release shape only.
- v4 running: taper the offset budget before touchdown; end H's hold at touchdown + 0.3 s (release).

ASSUMPTIONS (cont., v3/v4):
20. Hold closures = synthesized Dex3 grasp (NOT EgoHand) because EgoHand-initialized closures lose contact (numbers above).
    This departs from the stated preference → user to decide.
21. Offset = cubic B-spline on 0.1 s knots; bottle acceleration capped at max(5 m/s², base path); waist ≤ 80% of range.
22. (v4) H releases the bottle at touchdown + 0.3 s (bottle resting on the table) instead of holding to the last frame.

## Dex3 retarget v4 (final candidate)
- Offset budget tapered over 0.5 s after lift-off / before touchdown; H released at touchdown + 0.3 s. Object acc max 5.01
  (f275, end of C's fade-out), at the lift-off / touchdown blends 2.1 / 2.9 m/s². H thumb p90 7.2 mm (v3 16.2). Stills checked:
  release clean, no penetration into the resting bottle.

## User review (2026-11-26, after 11am)
- Approved: synthesized hold grip (#20: grasping is simple enough to synthesize for now); release 0.3 s after touchdown (#22);
  bottle path adjusted for the robot embodiment (#15) — answered: v4 offset vs the scaled human path max 3.56 cm, p95 while
  held 3.50 cm (at budget through C's carry), H's lowering ≤ 1.2 cm; tilt ≤ 12.07° (carry ≤ 5.2°, H lowering ≤ 2.2°); 0 at rest.
- User: everything checks out. Re-leveling automation stays a future TODO. Asked about grasp heights → answered: from the
  SMPL-X palm projected on the tracked bottle axis (median per hold, scaled), then clamped / adjusted (see #17).
- User: band gap / grasp heights fine (overlap margin only nudged C 2 mm, caused by raising H; human hands were 12.8 cm apart).
- **User approved training on v4** (2026-11-26). Run `handover_new_t05_dex3_v1` (from scratch, 2048 envs, pi_batch 512,
  check-ins every 4k to 12k) being set up by a subagent: Inspire v9c bottle recipe carried over to Dex3 where the flags apply.

## Training `handover_new_t05_dex3_v1` (launched 2026-11-26 23:53 PST; logged as FEATS.md Feat 6)
- train_multi --hand dex3 --dex_hands --n_max 2 --num_envs 2048 --pi_batch 512 --wm_batches 6 --term_anneal --psi 0.3,
  12k its, check-ins every 4k (`tools/run_checkins.sh`, host tmux `ck_handover_new_t05_dex3_v1`; check-ins in
  `results/handover_new_t05_dex3_v1.checkins.log`; renders `logs/handover_new_t05_dex3_v1/*_it{4000,8000,12000}_front.mp4`).
- Env: SM_HAND=dex3 SM_GRASP_V2=1 SM_W_GRASP=1 SM_W_HOLD=5 SM_HAND_Q_STD=0.5 SM_W_HAND=1.0 SM_W_FRATE=0.5 SM_FINGER_RESID=1
  SM_FINGER_MARGIN=0.6 SM_W_FRES=0.5 SM_OBJ_REL_HANDS=1 SM_OBJ_MU=1.0 SM_PAD_DIST=1 SM_STATIC_NJ=24 SM_STATIC_NCON=6.
- 2.1 it/s, 21.4 GB; at 1k: ep_ret 0.44→0.56, ep_len 30→59, term 0.86→0.59, wrap 0.77-0.81. Disk 139 GB free (not 16).

ASSUMPTIONS (cont., training):
23. Inspire v9c bottle recipe carried over; SM_FINGER_MARGIN 1.7 → 0.6 (FK check: beyond ~1.0 the Dex3 thumb target curls
    past the bottle; 0.6 = pads aimed 16-30 mm into it, ~0.7-0.9 Nm squeeze at kp 1.5).
24. SM_FINGER_YAW dropped (Dex3 thumb_0 limits not mirrored → would swing thumbs ~1 rad opposite ways); SM_GRASP_ROLE off
    (box-only); SM_PAD_DIST on (Dex3 tip capsule r 1.09 cm).
25. Static-box contact budget lowered to 24 rows / 6 contacts per box (26 boxes × 96 rows OOMed at step 1); no overflow
    warnings seen, peak contacts not measured.
26. No μ 0.7 stress evals in the loop (run later).
- **4k check-in (00:26):** 3/3 evals complete the whole take (536/536 steps). Bottle error: giver 3.0-3.2 cm, both
  5.5-5.6, receiver 4.3-4.7, placed 1.5-3.0 cm; tilt vs ref 4-10°. Grasp: wrap 1.00 both hands, 3/3 tips touching, slip
  0.3 (C) / 0.6 (H) mm/step; thumb opposition H 0.93, **C 0.00-0.06** (C's thumb touches, 1.0 cm, but sits < 90° around the
  axis from the fingers — a side/hook grip; the ref's C thumb is 2.0 cm off by this metric too). Render checked
  (`logs/handover_new_t05_dex3_v1/handover_new_t05_dex3_v1_it4000_front.mp4`). Train ep_len 231-245, term 0.13.
- User (4k render): motion fully executed but "a little bit jerky"; watch how it improves. New metric
  `hoi/tools/smoothness_eval.py <run> <iter> <ref> <take>` (RMS accel / jerk, 3 evals vs ref). 4k: body acc C 20.9 / H 13.1
  rad/s² (ref 8.5 / 4.6, ~2.5-2.8x), body jerk ~2x ref, root acc 3.0 / 1.9 m/s² (ref 1.7 / 1.2), object acc 4.4 (ref 1.1),
  fingers ≈ ref.
- **8k check-in (00:59):** 3/3 complete. Bottle err giver 3.1-3.3 cm, both 5.1-5.2, **receiver 1.9-2.1 (4k 4.3-4.7)**, placed
  2.1-2.6; tilt ≤ 6° (4k up to 10); 'held' frames 382/519 (4k 243). Smoothness: H body acc 7.4 (ref 4.6; 4k 13.1),
  C 17.1 (ref 8.5; 4k 20.9); object acc 2.7 (4k 4.4, ref 1.1). Grasp: wrap C 0.95 / H 1.00, 3/3 touching, slip C 1.1 /
  H 0.5 mm; **thumb opposition 0.00 for both** (H was 0.93 at 4k) — holds are stable but thumb not ≥ 90° around the axis
  from the fingers. Render: at 4.6 s C's hand looks high on the bottle near the cap (watch at 12k). Train term 0.08.
- **Correction (user):** the Dex3 single digit is the thumb and the hand always opposes it to index+middle. The "opp" metric
  in grasp_quality_eval (thumb TIP ≥ 90° around the axis from the finger TIPS) is a poor proxy on Dex3: curled fingertips
  wrap around a 3 cm-radius bottle toward the thumb's angle. Disregard opp 0.00 at 8k. Subagent replacing it (Dex3 only)
  with a contact-normal opposition test + recomputing ref / 4k / 8k.
- Opposition metric fixed (Dex3 contact normals): right hands opp 1.00 for ref (170°), 4k (~110-118°), 8k (106°); stills
  confirm thumb on the far side. 8k angle 106° is close to the 90° threshold (fingers wrap further than the ref's 170°). FEATS.md updated.
- **12k check-in (01:33, run finished):** 3/3 complete. Bottle err giver **1.6** cm (8k 3.2), both **3.8-4.0** (5.1), receiver
  **1.1-1.3** (2.0), placed **0.8-1.0** (2.4); tilt ≤ 4°. Grasp: wrap 1.00, opp 1.00 (contact normals 107-109°), 3/3 touching,
  slip C 0.2 / H 0.1 mm. Smoothness: body acc C 16.2 (ref 8.5), H 8.0 (ref 4.6); object acc 2.1 (ref 1.1). Render checked:
  C side grip at carry, clean banded handover, H hold through set-down. Checkpoints `logs/handover_new_t05_dex3_v1/ckpt_0{04,08,12}000.pt`, last.pt.
  Evals still improving 8k→12k (not plateaued); C remains ~1.9x the reference in body acceleration.
- **μ 0.7 stress evals of 12k:** 3/3 complete, no drops; bottle err giver 1.6-1.7 / both 3.9-4.2 / receiver 1.1-1.3 /
  placed 0.4-1.2 cm, tilt ≤ 4°, wrap/opp 1.00, slip C 0.3 / H 0.2 mm (μ1.0: 0.2 / 0.1). H a bit rougher (body acc 9.4 vs 8.0).
  Render `logs/handover_new_t05_dex3_v1/handover_new_t05_dex3_v1_it12000_mu07_front.mp4`.
- Resumed from last.pt to 20k at 01:55 (host tmux `ck_handover_new_t05_dex3_v1_r2`); rows continue at 12050 (ep_len dips
  right after resume: 170 → 84, term 0.07 → 0.16 — watch). 16k check-in ~02:33, 20k ~03:10 PST.
- **16k check-in (~02:33):** 3/3 complete. Bottle err giver 1.6-1.7, **both 2.3-2.8** (12k 3.8-4.0), receiver 1.1, **placed
  0.3-0.4** (0.8-1.0) cm; tilt ≤ 3°. Grasp wrap/opp 1.00, slip 0.2 / 0.1 mm. Smoothness: **C body acc 11.6** (12k 16.2, ref 8.5),
  jerk 557 (867, ref 543); H 6.5 (8.0, ref 4.6), jerk 337 (ref 346); object acc 2.1. Still improving → continuing to 20k.
- **20k check-in (~03:10, run finished; ckpts 4k-20k + last.pt):** 3/3 complete. Bottle err giver **1.1-1.2**, both **1.5-1.6**,
  receiver 1.2-1.3, placed **1.9-2.0** (16k 0.3-0.4: worse); tilt ≤ 3°. Grasp wrap/opp 1.00, slip C 0.3-0.4 / H 0.2 mm.
  Smoothness: C body acc **10.3** (ref 8.5), jerk 508 (ref 543); H 6.7 / 346 (ref 4.6 / 346); object acc 2.1. Render checked:
  handover clean, bottle set upright on the table, H's hand on it. Candidates: 20k (best handover + smoothness) vs 16k (best placement).
- **User decision (2026-11-27): keep ckpt_020000.pt.** hoi changes committed as 2d4a17f (branch two-g1-carry, not pushed).
