# Two-G1 Bottle Handover: Results and Code Status

*As of 2026-12-10. Branch `soma-export-intermimic-credits`. Use this file as the source for the paper and the slides. Each number below comes from an eval file or log named in that section.*

## 1. Summary

- **Goal:** reproduce a recorded human-to-human bottle handover with two simulated Unitree G1 humanoids. The two people in the recordings are "C" and "H", and each robot takes one person's role.
- **Done: whole-body motion tracking.**
  - A single tracking policy reproduces all 11 recorded handovers on both robots.
  - Mean body-position error is **1.53 cm**.
- **Bottle handover: working on 5 of 11 takes.**
  - A second "residual" policy adds small corrections to the arms and fingers so the robots handle a real, simulated bottle.
  - Latest run (Dex3 v6, warm-started from v4): the bottle is picked up, handed over and set down **within 5 cm of its goal in 5 of 11 takes** (02, 03, 06, 08, 10; final error 0.5–4.7 cm). Four more takes run to the end but miss (5.3–19 cm); two (04, 05) still drop the bottle.
  - Eight residual runs so far; every earlier run had 0/11 at its final checkpoint.

## 2. Pipeline

1. **Capture:** multi-view video of two people handing over a bottle. 11 takes, with synchronized cameras (`BitCodeTimeSync/`).
2. **Human motion:** MaMMA multi-person markerless capture produces SMPL-X bodies. Exported through SOMA, with InterMimic credits (`mamma/`, `processing_ws/`).
3. **Bottle tracking:** the bottle's 3D path from the video (YOLO plus tracking), plus who holds it in each frame and with which hand.
4. **Retargeting:** GMR maps each person to a G1 (29 joints), with a per-person height scale and a fix for hand contact during the grasp (`GMR/`).
5. **Whole-body tracker:** SuperMimic / mjlab PPO, `SuperMimic-GenCoord-G1`. One policy covers all 11 takes and both roles (`supermimic/`).
6. **Residual handover stage:** our own code (`handover_rl/`).
   - The frozen tracker drives both robots. A PPO residual adds bounded corrections to the body joints (at most 0.15 rad) and the hand joints (at most 0.5 rad).
   - The scene has a physical bottle and two pads that the bottle stands on.

## 3. Results

### 3.1 Whole-body tracker (done)

All 11 takes, 10,000 iterations. Log `supermimic/logs/SuperMimic-GenCoord-G1/2026-12-08_22-16-02`; numbers in `renders/eval_summary.md` and `renders/eval_all.json`.

| Metric (mean over 22 clips: 11 takes × 2 robots) | Value |
|---|---|
| Body position error | **1.53 cm** (range 0.94–2.49 cm) |
| Root (anchor) position error | 3.35 cm |
| Joint angle error | 0.236 rad |
| Episodes completed | 22 / 22 (no falls) |

- The robot playing C (the person who receives) tracks slightly worse than the robot playing H: about 1.8 cm against 1.3 cm on average.
- Renders: `renders/take_XX_ego.mp4`, `take_XX_mamma_*.mp4` and `take_05_4view_bottle.mp4`.

### 3.2 Residual handover stage (in progress)

**Success** means the bottle follows its recorded path through the handover and ends within 5 cm of its final position.

**Body error** is the tracking error while the residual is running. For comparison, with zero residual it is C 2.0 / H 1.1 cm with the Inspire-style hands and C 2.2 / H 1.4 cm with Dex3.

All runs use 1024 parallel environments and train for about 2 h on REAL-1, a single GPU.

| Run | Hand | Main change | Iterations | Success | Body error C / H (cm) | Palm-to-bottle gap | Outcome |
|---|---|---|---|---|---|---|---|
| v1 | Inspire-style (6 joints per hand) | first version | ~3,000 (stopped) | 0/11 | n/a | 30–45 cm | Bug: bottle placed 11 cm too low |
| v2 | Inspire-style | bottle position fixed | 6,000 | 0/11 | 3.8 / 3.6 | ~23.5 cm (take 05) | Hand arrives with fingers already closed and knocks the bottle off |
| v3 | Inspire-style | fingers close only near the bottle, approach reward, larger pads | 1,000 (stopped at ~2,000) | 0/11 | 3.3 / 2.5 | **2.5–2.8 cm** (take 05) | Reaches the bottle, but the hand lifts away without it |
| Dex3 v1 | Dex3 (7 joints per hand) | real Unitree Dex3 hand geometry | 6,000 | 0/11 | 3.9 / 4.5 | 3.4–8 cm on 9 of 11 takes | Bottle stays on its pad (drifts 2–3 cm) but is never lifted |
| Dex3 v2 | Dex3 | stronger palm rewards, new reward for lifting the bottle | 6,000 | 0/11 | 4.2 / 4.6 | 6–23 cm on 10 of 11 takes (take 01: 110 cm) | In training, hands touch the bottle and lift it a little (contact and lift rewards 0.31); in eval the bottle stays within 2–5 cm of its path but is never carried |
| Dex3 v3 | Dex3 | reference bottle moved against the holding palm (the retargeted palm sat inside the bottle); lift reward needs palm contact | 6,000 | 0/11 | 4.0 / 4.5 | **2.3–8 cm on 9 of 11 takes** (take 08: 2.3, take 10: 2.7) | Closest yet: C's palm on the bottle and closed during holds; bottle slips and is not carried |
| Dex3 v4 | Dex3 | per-take table placement clear of the reference, solid tabletop (hands + bottle), offsets 8 cm | 6,000 | 0/11 strict (final < 5 cm); **2/11 carried to the end** (takes 05, 10: final 10.0 / 8.6 cm) | 4.5 / 3.3 | **1.1–4.2 cm on 9 of 11 takes** | First complete handovers: bottle carried and passed through the whole take on takes 05 and 10, but set down 9–10 cm from the goal |
| Dex3 v5 | Dex3 | hold labels trimmed to palm reach (fixes take 09), still bottle at rest, placement reward | 6,000 | 0/11 (none run to the end at 5,999; takes 03, 11 at 5,000, ending ~26 cm off) | 4.0 / 3.6 | 1.7–3.3 cm on 7 of 11 takes | Take 09 now runs 341 frames (was 10); hands reach the bottle more consistently, but no complete handover |
| **Dex3 v6** | Dex3 | warm start from v4 `model_5000`, placement weight 2 (was 6 in v5); crashed on a NaN at ~1,295, resumed from its 1,000 checkpoint with a blow-up guard (`v6b`) | 1,000 + 5,000 | **5/11** (02: 2.8, 03: 0.5, 06: 4.7, 08: 2.9, 10: 4.5 cm); 9/11 run to the end | 4.9 / 3.6 | **0.4–1.5 cm** on the 5 successes | **Best run.** Complete handovers with accurate placement. Takes 04 and 05 drop the bottle (frame 99 / 153); 09 and 11 just miss (5.3 / 5.6 cm) |

- Dex3 v6 renders of each successful take (MP4 + GIF) and the failing take 05 are in `renders/dex3_v6b/` (`take_XX_it4999.*`, eval in `eval_final_summary.txt`).
- Each run has its own render and eval folder under `renders/<run>/`, for example `take_05_final.mp4` and `eval_final.json`.
- A full log of the runs and the reasons for each change is in `handover_rl/progress.md`.

### 3.3 Grasp test, one hand, outside RL

`handover_rl/tests/grasp_test_dex3.py`: a single Dex3 hand closes around a standing bottle (7.2 cm diameter, 25 cm tall, 0.4 kg) and lifts 20 cm.

| Palm offset from the bottle's centreline | Result |
|---|---|
| −3 to 0 cm | Lifts **19.2–19.6 cm of 20**, bottle stays upright. Holds at both finger stiffnesses tested (5 and 10) and friction 1.0 and 1.5. |
| +1.5 cm (too far forward) | Tips the bottle over |

**Conclusion:** the Dex3 hand can physically hold the bottle. The remaining problem is getting the RL policy to put the hand there and close it.

## 4. Current issues

0. **The retargeted reference hand is inside the bottle.** During holds, C's reference palm was 1.0–2.2 cm from the bottle axis (radius 3.6 cm). The retarget's contact fix pulls the scaled human wrist onto the bottle centre line and the robot palm sits about 2 cm off the wrist. Scaling is not the cause (body and bottle use the same 0.865–0.869 root scale). Fixed in `prep.py` by moving the hold-time reference bottle against the palm (6–9 cm shift); measured with `handover_rl/tests/ref_palm_gap.py`.

1. **Handover not yet reliable:** 5/11 in Dex3 v6 (every earlier run: 0/11). Takes 04 and 05 drop the bottle early; 01 and 07 carry it but set it down 9–19 cm off. Warm-starting from the previous best run was what made the difference.
2. **Tracking gets worse with the residual:** body error rises from about 1–2 cm to about 3–4.5 cm. The policy bends the robots away from the recorded motion to reach the bottle without getting the handover in return.
3. **Bugs found along the way.** Worth stating in the paper as lessons learned:
   - The bottle-track position is the bottle's **base**, not its centre. This put the simulated bottle 11 cm low (v1).
   - The finger hinge axis had the wrong sign in our Inspire-style hand, so the fingers curled away from the palm in v1–v3.
   - The first grasp test moved the hand by teleporting it. Simulated friction then cannot carry an object, so the test failed for any hand. The corrected test moves the hand through joints.
4. **Hand model:**
   - The Inspire hands on the real robots have no simulation model on our machines, so we built a simplified 6-joint version. It hasn't been re-tested since the fixes above.
   - Dex3, from Justin's G1 model, is the current default. The setting `HR_HAND=dex3` or `HR_HAND=inspire` switches between them.
5. **Recorded bottle data is noisy:** short "who holds the bottle" segments of under 10 frames are filtered out, and a "hold" during which the bottle sits still on the table is relabelled as resting.
6. **Infrastructure:**
   - Training runs on REAL-1, reached over Tailscale. REAL-1 dropped off the network once overnight; training was unaffected.
   - The private `UCR-CISL/supermimic-multi` repository, which has a multi-robot interaction setup, was not accessible, so the residual stage was written from scratch on top of public SuperMimic and mjlab.

## 5. Code status

| Part | Location | Status |
|---|---|---|
| Capture processing, MaMMA, SOMA export | `processing_ws/`, `mamma/` | Done |
| Bottle tracking | `processing_ws/`, `renders/take_05_4view_bottle.mp4` | Done (YOLO version) |
| Retargeting to G1 | `GMR/` | Done |
| Whole-body tracker | `supermimic/`, log `2026-12-08_22-16-02` | Done, frozen |
| Residual environment (bottle, pads, rewards, terminations) | `handover_rl/env.py` | Working, being tuned |
| Residual PPO, eval, render | `handover_rl/residual.py` (`smoke`, `train`, `eval`, `render`) | Working |
| Data prep (motions with hand joints added, bottle path, grip schedule) | `handover_rl/prep.py` | Working |
| Hands | `handover_rl/hands.py` (Inspire-style), `hands_dex3.py`, chosen in `handsel.py` | Dex3 is the default |
| Grasp tests | `handover_rl/tests/` | Dex3 passes |
| Run log | `handover_rl/progress.md` | Up to date |

**Residual policy details:**
- **Actions:** 62 in total, 31 per robot (24 body joints, at most 0.15 rad, plus 7 Dex3 hand joints, at most 0.5 rad).
- **Networks:** the actor and critic are MLPs. The actor's last layer starts at zero, so training begins from pure tracking.
- **Main rewards:**
  - **Bottle tracking:** two terms at 3 cm and 10 cm.
  - **Palm contact / approach:** two terms at 4 cm and 12 cm.
  - **Bottle lift** (new in Dex3 v2).
  - **Bottle upright.**
  - **Keep the free hand clear.**
  - **Body tracking:** the tracker's own reward terms.
  - **Residual size penalty.**
- **Terminations:** the bottle is more than 30 cm from its path, or it falls below the pads.

## 6. Suggested framing for the paper and slides

- **Contribution 1:** a pipeline from markerless capture of two people to two humanoids, with one tracker covering 11 handovers at 1.5 cm body error.
- **Contribution 2:** a residual RL stage for object interaction on top of a frozen tracker, with a physically simulated bottle and dexterous hands. The results so far are negative or partial, and the lessons from them are worth reporting: the bottle reference point, the hand model and grasp validation, and the trade-off between tracking and reaching.
- **Figures available:** 4-view render with the tracked bottle (`take_05_4view_bottle.mp4`), per-take tracker renders, and residual renders per run (`renders/<run>/take_05_*.mp4`). Frames can be grabbed from any of them.
- **Pipeline figure:** `renders/take_05_pipeline/` has take 05 at each stage: 1 video, 2 MaMMA masks, 3 SMPL-X projection (+3b 3D preview), 4 object tracking, 5 G1 reference, 6 residual result.
