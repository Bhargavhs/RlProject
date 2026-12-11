# RL Project: two humanoids carrying an object, from human capture to a G1 tracker

From a multi-camera capture of two people carrying the x3 wheeled robot to two Unitree G1 humanoids tracking the same motion in simulation with a frozen [SuperMimic](https://github.com/HybridRobotics/supermimic) tracker. A second line of work, in `goal_conditioning/`, trains a goal-conditioned two-G1 + Inspire-hand bottle handover that sets the bottle down at goals it never trained on.

![pipeline](docs/data_flow.png)

```
Capture (3 exo cams + GoPros for sync)
  │  1. processing_ws/   MaMMA → SMPL-X for both people  +  x3 6-DoF track  +  grasp / lift-off / set-down / release
  ▼                      → processing_ws/processing_rl/export/<session>/take_XX.npz
  │  2. tools/ + GMR/    SMPL-X → two G1s (+ x3, same scale), 50 fps SuperMimic motion files
  ▼                      → data/robot_carry_motions/take_XX_{C,H,x3}.npz
  │  3. supermimic/      train / evaluate the tracker, render MuJoCo videos
  ▼                      → supermimic/logs/…, data/robot_carry_renders/
  4. goal_conditioning/  goal-conditioned bottle handover (Inspire hands): train + evaluate on held-out start/goal pairs
                         → goal_conditioning/results/eval_all.json
```

## Demo GIFs

One GIF per stage, in pipeline order. They are about 90 MB in total, so they live in a [shared Drive folder](https://drive.google.com/drive/folders/1tmbD-gZKeOgHTOvN_oh-WVRoapx_WFk4) instead of git.

| GIF | Role |
|---|---|
| [`1_camera_views.gif`](https://drive.google.com/file/d/1iMiVmS1kENlXqYUIaL3qEOg4kXzai26t/view) | Stage 1 input: the synchronized multi-camera views of a handover take. Every later step starts from these recordings. |
| [`2_egohand.gif`](https://drive.google.com/file/d/19l2aoNPvE3ocqCa3xjndrNkupkxFrLYU/view) | Egocentric hand tracking on the wearer's camera view. It gives the human hand pose during the grasp, used as a reference for the robot hands. The current x3 carry pipeline does not use it. |
| [`3_mamma_smplx_overlay.gif`](https://drive.google.com/file/d/1DBkK_w5W_KRMh29Vhv-JG6xxGyp7_CWY/view) | The MaMMA SMPL-X fit projected back onto the camera frames, to check that the recovered body motion matches the video. |
| [`4_object_tracking.gif`](https://drive.google.com/file/d/13NQF7gRPq8ef9p3Y0jL_DovyArxtdaP7/view) | The tracked 6-DoF pose of the carried object over the take, which supplies the object reference and the grasp / set-down events. |
| [`5_smplx.gif`](https://drive.google.com/file/d/14TCrUVGG5Pua2TvLXAregnUiSIg9lj14/view) | The recovered SMPL-X motion of both people, the output of stage 1 and the input to retargeting. |
| [`6_reference_g1_inspire.gif`](https://drive.google.com/file/d/1fJXV3H79BWn4GPuqTkVakP4QpaFkrJ39/view) | The retargeted reference: two G1 humanoids with Inspire hands and the bottle. This is the motion the policy is trained to track. |
| [`7_after_supermimic_goal_minus15cm.gif`](https://drive.google.com/file/d/1Dn65Mj3U4NXsF1BkrfJP9IL-66MWvFxh/view) | The trained goal-conditioned policy setting the bottle down at a goal moved 15 cm from the reference, a distance in the 12–15 cm test range. The result of stage 4. |

## Repository layout

| Path | What |
|---|---|
| `processing_ws/processing_rl/` | Capture processing for the RL_Project sessions. Start with `PROCESSING_CHECKLIST.md`. |
| ├ `handover/` | Generic per-take MaMMA recipe used by every session (`run_take_rl.sh`, `export_take_rl.py`, take splitting, sync) |
| ├ `robot_carry/work/` | robot_carry_test driver (`run_all.sh`, `shift_floor.py`) + take/timing metadata |
| ├ `object_track/rc_*.py`, `run_robot.sh` | x3 robot tracker: rest fit → SAM2 masks → 6-DoF silhouette fit → smoothing + contact events |
| ├ `mamma_presets/*.yaml.in` | MaMMA presets (rendered to `.yaml` by `setup.sh`) |
| └ `carry_table*/`, `new_handover/`, `egohand/`, bottle/table trackers | other sessions and earlier experiments (egohand is **not** used by the current pipeline) |
| `processing_ws/processing/` | Older box-carry pipeline; `processing_rl` imports helpers from it (`id_repair`, `export`, …) |
| `goal_conditioning/` | Goal-conditioned bottle handover: changed SuperMimic files + patch (`supermimic/`), reference building (`tools/`), evaluation scripts (`eval/`), outputs (`results/`). See its README. |
| `docs/` | Pipeline diagram |
| `tools/` | Retargeting, SuperMimic conversion, evaluation, rendering (table below) |
| `configs/mamma/` | robot_carry_test calibration + capture config (copied into `mamma/` by `setup.sh`) |
| `GMR/`, `mamma/`, `supermimic/`, `mjlab_research/` | upstream repos, git submodules pinned to the commits we used |
| `BitCodeTimeSync/` | camera sync tool (used before stage 1) |
| `supermimic-multi/` | teammate's unofficial reproduction (branch `box-lift-hoi`), reference only |

### `tools/`
| Script | Run from | Does |
|---|---|---|
| `rc_to_gmr.py` | MaMMA env | export → GMR input, `data/robot_carry_gmr/take_XX/{C,H,robot}.npz` |
| `retarget_rc_g1.py` | `cd GMR && uv run python ../tools/retarget_rc_g1.py` | SMPL-X → two G1s (shared scale 0.815, shoulder/hip yaw caps, per-robot floor fix) → `g1_pair.npz` |
| `g1_feet_check.py` | GMR | foot height sanity check |
| `g1pair_to_motion.py` | `cd supermimic && uv run python ../tools/g1pair_to_motion.py` | → `data/robot_carry_motions/take_XX_{C,H,x3}.npz` (50 fps) |
| `eval_tracker.py` | supermimic | deterministic eval, clip *i* in env *i*; `--out` metrics, `--qpos` robot states, `--bodies` body positions |
| `render_g1_carry.py` | `cd supermimic && MUJOCO_GL=egl uv run python ../tools/render_g1_carry.py` | MuJoCo videos with the real G1 model, reference ghosts and the x3 |
| `g1_viewer_json.py` | GMR | data for the web viewer |
| `core4d_to_gmr.py`, `retarget_core4d_g1.py` | | CORE4D test path (dataset no longer kept locally) |

## Setup

```bash
git clone --recursive git@github.com:Bhargavhs/RlProject.git && cd RlProject   # or: git submodule update --init
./setup.sh          # submodules, MaMMA configs, GMR body-model link, presets; creates paths.env
$EDITOR paths.env   # your SSD path and MaMMA python
```

`mjlab_research` is private (HybridRobotics); you need access to it for SuperMimic.

### Paths
Nothing in the code assumes a user name or drive. Every script reads:

| Variable | Default | Meaning |
|---|---|---|
| `RLP_ROOT` | the repo, from the script's own location | repo root |
| `RLP_SSD` | `/media/bhargav/Extreme SSD` | drive with `RL_Project/<session>_undistorted` captures and `object_scans/x3_robot/` |
| `RLP_MAMMA_PY` | `python` | MaMMA env python, for the capture shell scripts |
| `RLP_MULTIROBO_WS` | – | only the old box / egohand scripts (FoundationPose, IsaacCapture) |

Shell scripts load `paths.env` themselves. For a Python script run directly: `set -a; . ./paths.env; set +a`.

### Environments
1. **MaMMA** (capture processing): conda env `mamma`, Python 3.11, follow `mamma/README.md`, then `python -m inference doctor`.
   - Pin torch when installing pip layers, or SAM-2 pulls a newer CUDA build:
     constraints `torch==2.5.1+cu124`, `torchvision==0.20.1+cu124` with `--extra-index-url https://download.pytorch.org/whl/cu124`.
   - MaMMA weights and SMPL-X need accounts on their sites: run the download yourself in your own terminal and type the passwords there (never put them in a file or chat).
   - Don't put conda envs on an exFAT drive (no symlinks).
2. **GMR**: `cd GMR && uv sync` (body models come from MaMMA's SMPL-X via `setup.sh`).
3. **SuperMimic**: `cd supermimic && uv sync` (uses `../mjlab_research`). No wandb account needed: prefix runs with `WANDB_MODE=offline`.

## Data (not in git)
Raw captures, object scans, MaMMA outputs, exports, motions, checkpoints and videos stay out of git (see `.gitignore`).
- Raw captures + object scans: the external SSD (`RLP_SSD`).
- Per-take exports: `processing_ws/processing_rl/export/robot_carry_test/take_XX.npz` (~1 MB each), the hand-off point between stage 1 and 2. Share these to skip stage 1.
- `data/robot_carry_motions/`: the 24 G1 motion clips (+ x3 tracks), the hand-off point to SuperMimic.
- Frozen tracker v2: `supermimic/logs/SuperMimic-GenCoord-G1/2026-11-29_11-13-06/` (`actor.pt`, `world_model.pt`, `critic.pt`).

## Running

```bash
# 1. capture → SMPL-X + x3 track   (session robot_carry_test, 12 takes)
bash processing_ws/processing_rl/robot_carry/work/run_all.sh take_01 take_02 ...
bash processing_ws/processing_rl/object_track/run_robot.sh take_01 ...        # GPU_TAKES=... to pick takes

# 2. retarget to two G1s
python tools/rc_to_gmr.py                                                      # MaMMA env
(cd GMR && uv run python ../tools/retarget_rc_g1.py)
(cd supermimic && uv run python ../tools/g1pair_to_motion.py)

# 3. train / evaluate / render the tracker
cd supermimic
M=$(ls ../data/robot_carry_motions/take_*_[CH].npz | paste -sd,)
WANDB_MODE=offline uv run src/supermimic/scripts/train.py SuperMimic-GenCoord-G1 --motion_file "$M" \
    --runner.run_name carry_tracker --runner.max_iterations 20000 --runner.save_interval 2000          # ~45 min, 1 GPU
uv run python ../tools/eval_tracker.py --run_dir logs/SuperMimic-GenCoord-G1/<run> \
    --motions '../data/robot_carry_motions/take_*_[CH].npz' --out logs/eval.json --qpos ../data/robot_carry_motions/qpos.npz
MUJOCO_GL=egl uv run python ../tools/render_g1_carry.py --qpos ../data/robot_carry_motions/qpos.npz
```

## Status (2026-12-10)

### Carry tracker (x3 robot, two G1s)
- **Stage 1:** 12 takes processed. x3 tracking IoU 0.59–0.80. Events always in order grasp → lift-off → set-down → release. Weakest takes: 08, 09, 12.
- **Stage 2:** 24 G1 clips (C and H per take).
- **Stage 3:** tracker v2 completes 24/24 clips in simulation, mean body error ≈ 3.5 cm.
  - Known issues: take_02_C kneels during the deep squat; take_10_H is close to falling (floor drift up to ~44 cm).
  - G1 wrists stop ~8–10 cm from the x3 surface. Retargeting doesn't target contact, and the G1 model has no fingers.

### Goal-conditioned bottle handover (`goal_conditioning/`)
Success = no fall or drop, bottle within 5 cm of the goal and within 20° of upright. Each held-out pair is run once clean and five times with action noise.

| Policy | Test | Success |
|---|---|---|
| take_06, 52k | 13 held-out pairs, goals up to 10 cm | 91% (71 of 78) |
| take_06, 52k | goals 12–15 cm, never trained | 94% (90 of 96) |
| take_06, 62k | goals 12–15 cm after the 15 cm stage | 99% (95 of 96) |
| takes 02 05 06 07 08 10 11, 60k | 61 held-out pairs | 83% (305 of 366) |

On the 7-take policy, takes 02, 05, 06 and 07 succeed on every rollout. All failures come from take_08 (69%), take_10 (58%) and take_11 (46%). Full numbers: `goal_conditioning/results/eval_all.json`.

### Next
1. Fix the weak takes (08, 10, 11) in the multi-take policy.
2. Contact-aware retargeting for the x3 carry: pull each palm onto the x3 between grasp and release.
