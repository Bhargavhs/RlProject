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
