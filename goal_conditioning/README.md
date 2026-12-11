# Goal-conditioned bottle handover

Code for the goal-conditioned two-G1 + Inspire bottle handover: the policy sees the next 10 reference frames plus the bottle's start and goal, and sets the bottle down at goals it never trained on.

Copied from `UCR-CISL/supermimic-multi`, branch `two-g1-carry`, commit `af2bd18` (results from `89ce519`). Those commits are not pushed to that repository.

![training and testing flow](../docs/goal_conditioning_pipeline.png)

Training is world-model RL: the policy is updated on imagined 32-step rollouts inside a learned world model. Checkpoints are saved every 2,000 iterations and the best ones are tested on start/goal pairs never trained on.

## Contents

- `supermimic/`: changed SuperMimic files (goal observations, start/goal pair sampling, set-down phase, multi-take training and evaluation). The same changes as a patch: `supermimic_goal_conditioning.patch`, which applies with `git am` on top of `two-g1-carry` commit `f3cc989`.
- `tools/`: reference building. `make_goal_variants.py` makes start/goal pairs from one take (set-down arm moved to the goal), then `smooth_variants.py` and `add_goal_phase.py`; `align_table.py`, `bottle_hull.py`, `bottle_visual.py`, `preroll_takes.py` and `snap_static_sizes.py` prepare the table and the scanned bottle; `run_checkins_multi.sh` runs the check-in evaluations during training.
- `eval/`: evaluation and diagnostic scripts (`success_eval.py`, `eval52.sh`, `eval_final.sh`, `jitter.py`, `make_eval_json.py`, ...). Run them from the supermimic-multi checkout with this folder copied in as `eval/`.
- `results/`: evaluation outputs only (text summaries and `eval_all.json`).

## Results

Success = no fall or drop, bottle within 5 cm of the goal and within 20° of upright; each held-out pair is run once clean and five times with action noise.

| Policy | Test | Success |
|---|---|---|
| take_06, 52k | held-out goals up to 9 cm | 91% |
| take_06, 52k | goals 12–15 cm, never trained | 94% |
| take_06, 62k | goals 12–15 cm after the 15 cm stage | 99% (95 of 96) |
| takes 02 05 06 07 08 10 11, 60k | 61 held-out pairs | 83% |

Per-take results of the 7-take policy (60k, held-out pairs):

| Take | Pairs | Success |
|---|---|---|
| 02, 05, 06, 07 | 8, 8, 13, 8 | 100% |
| 08 | 8 | 69% |
| 10 | 8 | 58% |
| 11 | 8 | 46% |

Seven pairs never succeed: take_08_g006, take_10_g001/g003/g007, take_11_g002/g004/g007. Takes 08, 10 and 11 account for all 61 failed rollouts.

All tests in one file: `results/eval_all.json` (protocol, per-test summary, per-take summary for the 7-take policy, every pair's success / survival / median distance, and the 52k jitter numbers), built by `eval/make_eval_json.py` from the text summaries.

Details: `results/eval52_setdown.txt`, `results/eval_s3_62000_far.txt`, `results/eval_mt_60000.txt`.
