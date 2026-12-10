# Residual handover stage: progress log

Frozen tracker: `supermimic/logs/SuperMimic-GenCoord-G1/2026-12-08_22-16-02` (all 11 takes, 10k iterations,
eval 1.53 cm mean body-position error). Residual runs: `supermimic/logs/handover_residual/` on REAL-1.
Renders for each run: `renders/<run>/` (videos are git-ignored).

## Pre-check: tracker alone with the new hands (2026-12-09)
- Both G1s with primitive Inspire hands, bottle and table pads, zero residual: body error C 2.0 cm, H 1.1 cm on
  all 11 takes. The tracker carries over.
- The bottle is lost on every take once the reference lifts it (palms 6-10 cm off).

## v1 `2026-12-09_02-09-29_handover_residual` (stopped at ~3,000 iterations)
- Settings: 1024 envs, ALPHA_BODY 0.15 rad, ALPHA_HAND 0.5 rad, start/end offsets up to 15 cm, pads 30 x 30 cm,
  bottle_lost at 30 cm.
- At 1,000 iterations: no grasp. C's gripping palm 30-45 cm from the bottle.
- Cause: a prep.py bug. `bottle_pos_w` is the bottle's **base**, and prep used it as the centre, so the sim
  bottle sat about 11 cm low. (The hand labels were checked and are correct on all takes.)

## v2 `2026-12-09_02-58-09_handover_residual_v2` (6,000 iterations)
- Change: the bottle is placed at its centre (commit 2e4f623). Reference palms are now about 9 cm from the bottle
  centre during holds, for both robots.
- At 1,000 iterations: episodes 130 -> 151 steps, bottle_lost endings 8.1 -> 6.8. C's hand arrives about 5 cm
  low with the fingers already closing, knocks the bottle about 18 cm off its pad, and the bottle falls.
- Ideas if it doesn't improve: larger pads, close the fingers later (when the palm is at the bottle), a
  pre-grasp approach reward.

### v2 result (6,000 iterations, `model_5999.pt`)
- Eval, zero offsets, all 11 takes: **success 0/11**. Every episode ends with the bottle 30 cm off its path,
  between frame 38 (take 04) and frame 473 (take 01).
- Body error rose to C 3.8 / H 3.6 cm (from 2.0 / 1.1): the residual bends the arms with no gain.
- `palm_contact` reward stayed near zero (0.011): the hands almost never reached the bottle while they should hold.
- Overnight follow-up was missed: the laptop's waiting job crashed (Windows "fork: resource unavailable") and
  REAL-1 then dropped off Tailscale. Training itself finished on REAL-1.
- Renders / eval: `renders/v2_handover_residual/`.

## v3 `handover_residual_v3` (6,000 iterations, started 2026-12-09 ~11:15)
Changes, from the v2 failure (C's hand reaches the bottle with the fingers already closing, knocks it off a
small pad, and the bottle falls):
- **Finger closing gated by palm distance** (residual.py `compose`): a hand closes only when its palm is within
  6 cm of the bottle surface, fully at 3 cm.
- **Approach reward** `palm_approach` (std 12 cm, weight 2.0), plus `palm_contact` now also counts hands that
  will hold within 0.5 s.
- **Pads 30 -> 44 cm** and their own collision group (bit 8): pads touch only the bottle. Bigger pads that
  also touched the hands / legs raised H's zero-residual body error to 5-11 cm; with bit 8 it is back to 1.1 cm.
- Zero-residual check after the changes: body C 2.0 / H 1.1 cm (same as the pre-check).

### v3 at 1,000 iterations
- Eval: 0/11, but the approach works now: on take 05, C's palm sits 2.5-2.8 cm from the bottle through the hold
  window (frames 95-140) and the bottle stays upright on its pad (v2: knocked off). Mean palm gap while holding,
  take 05: 4.5 cm (v2 final: 23.5 cm). Body error C 3.3 / H 2.5 cm.
- New failure: at the lift (~frame 160) the hand rises without the bottle. The closed hand does not hold it.
- Next: test the grasp on its own (one hand around the bottle, close, lift) to see whether the primitive hand can
  hold a 7.2 cm, 0.4 kg bottle at all (finger strength 2 N m, friction 1.0, wrap geometry).
- Renders / eval: `renders/v3_handover_residual/`.

### Grasp test (one hand, one bottle, CPU) -> v3 stopped at ~2,000 iterations
`handover_rl/tests/grasp_test.py`: a hand on a mocap wrist next to a standing bottle closes, then lifts 20 cm.
- **Bug found:** the four fingers' hinge axis had the wrong sign in `hands.py`, so they curled **away** from the
  palm. Every run so far (v1-v3) trained with hands that could not wrap the bottle. Fixed (curl axis `(0, 0, n)`).
- With the fix the fingers close correctly, but no tested placement lifts the bottle: with the palm centred
  on it, the fingers swing past its edge; with the finger bases moved onto it, the hand tips it over
  (bottle ends lying on its side). Stronger fingers (10 kp, 5 N m) and friction 1.5 don't change that.
- Conclusion: the primitive Inspire-style hand needs real design work (finger lengths / base positions / thumb
  opposition) before RL can use it. v3 stopped, since it trained on the backwards fingers.
- Option: Justin's Dex3 model (`assets/g1_29dof_dex3.xml`) has measured hand geometry and collision shapes.
  Run the same grasp test on it first.

### Correction: the "primitive hand can't lift" result was a test artifact
The first grasp test moved the hand by teleporting a mocap body. MuJoCo's friction acts on velocities, and a
teleported hand has zero velocity, so no hand could carry the bottle in that rig (Dex3 failed it too, with an
89 N grip). The fixed test drives the wrist through actuated slide joints. The Inspire-style hand, with the
finger-direction fix, has **not** been re-tested in the fixed rig yet.

## Dex3 hands (Justin's model) `handover_residual_dex3_v1` (6,000 iterations, started 2026-12-09)
- `hands_dex3.py`: each `{side}_hand_palm_link` subtree of `assets/g1_29dof_dex3.xml` grafted onto mjlab's G1
  `wrist_yaw_link` at the Dex3 mount; collision shapes only (no STL meshes needed). 7 joints per hand; robot
  34.7 kg. `handsel.py` picks the hand (`HR_HAND=dex3`, the default now, or `inspire`); Dex3 data is in
  `data/handover_rl_dex3/`.
- Grasp test (`tests/grasp_test_dex3.py`, fixed rig): with the palm within 3 cm of the bottle's centreline the
  hand lifts it 19.2-19.6 cm of 20 and keeps it upright, at 5 or 10 kp and friction 1.0 or 1.5. Too far forward
  (+1.5 cm) it tips the bottle over.
- Zero-residual check: body error C 2.2 / H 1.4 cm (Inspire hands: 2.0 / 1.1).
- Training settings as v3 (gated closing, approach reward, 44 cm bottle-only pads); 62 residual actions.
- **Result (6,000 iterations):** 0/11. Episodes about twice as long as at iteration 1,000; the palm gets within
  3.4-8 cm on 9 takes and the bottle drifts only 2-3 cm, but it is never lifted (it ends about 30 cm from the
  final spot in every take). Body error C 3.9 / H 4.5 cm. Render and eval in `renders/dex3_v1_handover_residual/`.

## `handover_residual_dex3_v2` (6,000 iterations, started 2026-12-09)
- palm_contact 1.5 -> 3.0, palm_approach 2.0 -> 4.0.
- New `bottle_lift` (weight 3.0): while the reference says the bottle is held, its height above its resting height on
  the pads, saturating at 10 cm.
- **Result (6,000 iterations):** 0/11, body error C 4.2 / H 4.6 cm, palm gap 6-23 cm (worse than dex3_v1).
  Training showed lift reward 0.31: the policy bumped the bottle up without holding it.

## Reference check: the retargeted hand sits INSIDE the bottle
`tests/ref_palm_gap.py` (forward kinematics of the reference motions, Dex3 palm site vs the bottle path):
- During holds, C's reference palm is **1.0-2.2 cm** from the bottle axis (takes 01, 03, 05, 09), i.e. 1.4-2.6 cm
  *inside* the 3.6 cm-radius bottle; H's is 3.3-4.3 cm on average but swings to 10 cm. The retarget's contact fix
  pulls the scaled human wrist onto the bottle centre line; the robot palm sits ~2 cm off the wrist, so it lands
  in the bottle. A simulated hand can't follow that path without shoving the bottle away. The 0.85-0.89 body
  scale isn't the cause: the bottle path is scaled the same way (root_scale 0.865-0.869).
- **Fix (prep.py):** while a robot holds, the reference bottle is placed against its palm: centre = palm site +
  (radius + 4 mm) along the palm normal projected across the bottle axis, averaged when both hold, blended over
  10 frames. This moves the hold-time bottle path 6-9 cm. After it, the palm sits 3.2-3.6 cm from the axis
  on average (target 4.0; lower values are the hand-over and blend frames).
- Zero-residual check after the fix: body C 2.3 / H 1.4 cm.

## `handover_residual_dex3_v3` (6,000 iterations, started 2026-12-09)
- Bottle reference snapped to the palm (above).
- `bottle_lift` now only pays while a holding palm is within ~3 cm of the bottle (x `palm_contact` std 3 cm).

## Table: placement and a solid tabletop (for the run after dex3_v3)
- **Why the robots walked through the table:** the scanned table's pose wasn't tracked; the render centred it
  between the bottle's start and end spots, and the reference motion's legs / hips are inside that footprint.
- **Placement (prep.py `place_table`):** per take, a grid search over yaw (+-30 deg around the start->end line) and
  centre shift (+-40 / +-35 cm) keeps both bottle spots 12 cm inside the edge and minimises the summed depth of
  reference body points inside the footprint below the top. Overlap: take_01 155 -> 14, take_09 112 -> 5,
  take_05 64 -> 0.1, take_03 / take_10 -> 0 (sum over every 2nd frame of both robots' bodies, metres).
  Stored in `take_XX_bottle.npz` as `table_c`, `table_yaw`, `table_k`.
- **Solid tabletop (env.py):** one slab (the scan's top at robot scale, 1.39 x 0.62 m) replaces the two pads;
  it collides with the bottle and the **hands**, not the bodies (the frozen tracker can't step around a table).
  Start/end offsets 15 -> 8 cm so the spots stay on the top.
- **Renders** draw the scanned table at that pose.
- Zero-residual check: body C 2.9 / H 2.2 cm (pads: 2.3 / 1.4); the extra error is hands catching the top's edge.

### dex3_v3 result (6,000 iterations)
0/11; body C 4.0 / H 4.5 cm. Palm gap 2.3-8 cm on 9 takes (best so far: take 08 2.3, take 10 2.7); bottle within
2-5 cm of its path on 8 takes, never carried (ends ~30 cm from the goal). Take 09 still ends at frame 10.
dex3_v4 (table placement + solid tabletop) started right after, `train_residual_dex3_v4.log`.

### dex3_v4 result (6,000 iterations) - first handovers carried to the end
- Takes 05 and 10 run the whole take (535/537, 294/296 frames): the bottle is handed over and set down **10.0 / 8.6 cm**
  from the goal. The strict success test (final < 5 cm) still counts 0/11.
- Palm gap 1.1-4.2 cm on 9 of 11 takes (v3: 2.3-8); takes 02 and 07 reach 404/448 and 365/376 frames.
- Body error C 4.5 / H 3.3 cm. Take 09 still ends at frame 10. Training: episode length 322, palm_contact 0.54.
- Renders: `renders/dex3_v4_handover_residual/` (take_05_final, take_10_final).

## Take 09 fix and `handover_residual_dex3_v5` (placement; 6,000 iterations, started 2026-12-09)
- **Why take 09 ended at frame 10:** its first hold label (H, from frame 12) starts ~18 frames before H's palm reaches
  the bottle (59 cm away at frame 12, 6 cm at frame 30). Snapping the bottle to that palm teleported the reference,
  and the bottle_lost check ended the episode.
- **Fix (prep.py):** each hold is trimmed to the frames where the holding palm is within 15 cm of the tracked bottle
  (take_09: 13 frames, take_04: 14, others 0); while nobody holds, the bottle reference stands still at the
  segment's median (the tracked path drifted 5-15 cm on the table). Zero residual: take_09 now runs 92 frames like
  the others; mean body C 2.8 / H 2.2 cm.
- **Placement reward** `bottle_place` (weight 6): after the last put-down, the bottle within ~4 cm of its goal
  and upright. Success needs < 5 cm at the end; v4 set it down 9-10 cm off.

### dex3_v5 result (6,000 iterations)
- Final: 0/11, no take runs to the end; body C 4.0 / H 3.6 cm; palm gap 1.7-3.3 cm on 7 takes (tighter than v4).
  Take 09 now runs 341 frames (was 10). At 5,000: takes 03 and 11 ran to the end but the bottle ended ~26 cm off.
- The placement reward did not improve put-downs; v4 (iteration 5,000: take 10 at 4.9 cm) is still the best policy.
- Milestones (eval + take 05 mp4/gif every 1,000) in `renders/dex3_v5_handover_residual/`.

## `handover_residual_dex3_v6` (6,000 iterations, warm start, started 2026-12-09 22:08)
- **Starts from dex3_v4 `model_5000.pt`** (the only strict success so far: take 10, 4.9 cm), actor and critic only,
  new optimizer and iteration count (`residual.py train --init`). Episode length at iteration 0: 344 (fresh run: ~100).
- Keeps v5's data fixes (hold labels trimmed to palm reach, still bottle at rest).
- `bottle_place` weight 6 -> 2: at 6, v5 handovers fell apart before the end (no take completed at 5,999).
- Milestones every 1,000 iterations (`jobs/milestones.sh`).

## Take 57 (not in training): pipeline run, start-of-take fixes in prep.py
- Ran the full pipeline on take_57 (footage only before): MaMMA + YOLO/SAM 2 bottle (IoU 0.86 / 0.75 / 0.91) in
  ~11 min, retarget, prep, then eval / render with dex3_v4 (5,000, 5,999) and dex3_v5 (5,999). Renders in
  `renders/take_57/` (first pass) and `renders/take_57/fixed/` (after the fixes below).
- Take 57 is recorded from the pickup on: C "holds" from frame 0 and the bottle rises 25 cm in the first second.
  All models lost it at frame 28. Three prep fixes (they also apply to the training takes on the next prep):
  1. a hold that starts while the bottle is still on the table starts once it has risen 2 cm (`LIFT_START`);
  2. a take whose first hold is before frame 50 gets a 50-frame still lead-in (first pose, bottle resting) (`PAD_START`);
  3. a resting bottle stands where the hand will grasp it (the palm-snapped spot at the next hold's start), or where
     it was let go: the tracked spot is inside the retargeted hand, and a reset there shoves the bottle away.
- After the fixes: dex3_v5 grasps it (palm gap 0.7 cm) and reaches frame 91 / 371 (was 28); dex3_v4 46-56.
  Unseen-take tracking: body C 2.8-4.2 / H 2.7-3.3 cm.

### dex3_v6 crashed (NaN) -> resumed as `handover_residual_dex3_v6b`
- v6 at 1,000: 0/11 strict, but **4 takes run to the end** (03, 05, 08, 10; final 15.9 / 19.7 / 17.3 / **5.6 cm**),
  palm gap 0.8-1.4 cm on those. Body C 4.6 / H 3.8 cm.
- At iteration ~1,295 rsl_rl stopped on a NaN observation (a simulation blow-up in some env).
- Guard: termination `bad_state` (non-finite or > 1 km / > 1 km/s root state of a robot or the bottle) resets that
  env, and the wrapper zeroes NaNs in that step's obs / reward.
- Resumed from v6 `model_1000.pt` for 5,000 more iterations (same data as v6: takes 01-11 not re-prepped).

### dex3_v6b final (4,999): 5/11 SUCCESS
- 02 (2.8 cm), 03 (0.5), 06 (4.7), 08 (2.9), 10 (4.5); 09 / 11 just miss (5.3 / 5.6); 01 / 07 end 8.9 / 19.0;
  04 / 05 drop the bottle (frame 99 / 153). Body C 4.9 / H 3.6 cm. No bad_state resets fired.
- Renders of the successful takes + take 05 in `renders/dex3_v6b/`.
