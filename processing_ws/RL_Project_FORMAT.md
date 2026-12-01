# RL_Project capture data (hand_over_test format)

New capture format (Nov 2026), used alongside the older `sensor-data*/26-*` mocap format (which may come back).
The old format and its pipeline (`multiagent-data-processing/processing/`) are left untouched; this format is
processed by `multiagent-data-processing/processing_rl/<session>/`.

## Updates (2026-11-26): read before processing a session

Checklist and lessons for processing any session: `multiagent-data-processing/processing_rl/PROCESSING_CHECKLIST.md`.
Corrections to the sections below (written for hand_over_test on 2026-11-15):
- **The SMPL-X world is NOT level after `fit_floor.py`**: lowest-foot plane fit gives 2.29 deg for hand_over_test take_03
  (this is the "H's feet +5.5 cm" open item below) and 4.41 deg for carry_table_test take_05 (table references floated
  5-17 cm and the robots dragged their feet). Check every session (snippet in the checklist, section 3).
- **Sessions**: hand_over_test (9 takes), carry_table_test (14 takes, own extrinsics; H did not cover at the start,
  `segment_takes.py --session_start`), and, after a rig move on 2026-11-22 (one shared new `extrinsics.json`):
  carry_table_4_agent_test (4 people, ego cams C / H / L / R), new_hand_over_test (olive bottle, long rolling folding table `rolling_table/rolling_table.obj`; silhouette-checked 2026-11-26),
  new_carry_table_test (2 people, pedestal table), robot_carry_test (2 people carry a small wheeled robot; mesh missing).
- **Ego files**: later sessions name the videos `Ego_Cam_<X>.MP4`; every session has `ego_cam_<x>.json` (C / H copied
  from hand_over_test, same GoPros; L / R calibrated 2026-11-25). The ego video is now used downstream (EgoHand fingers,
  ego hand-object / table fits), not only for sync.
- **Sync**: later sessions show the BitCode at the start and end. carry_table_test needed a piecewise exo clock
  (`exo_time.py` knots), not one line.
- **MaMMA tags**: `rl` plus `rl_fix` where 2D IDs were repaired (`repair_2d_ids.py`). Object meshes:
  `processing_rl/object_scans/` (tables Y-up, bottles Z-up, metres).

## Raw session layout (`RL_Project/<session>/`, e.g. `hand_over_test/`)

| file | what |
|---|---|
| `cam_{1,2,3}.mp4` | **exocentric** webcams, 1920x1080, fisheye. Used for MaMMA / SMPL-X / SuperMimic. |
| `cam_{1,2,3}.npz` | exo intrinsics: `K`, `D` (4, OpenCV fisheye), `image_size`, `model='fisheye'`. **Calibrated at 1280x720** -> scale K by video_size/image_size (x1.5) before use. |
| `extrinsics.json` | `cameras.<cam>.T_ref_cam` (4x4): pose of each exo cam in the **cam_1 frame** (`p_cam1 = T_ref_cam @ p_cam`), OpenCV axes, metres, AprilTag 36h11 0.5 m. **No gravity / floor** in it: the world frame (Z-up, floor z=0) must be estimated (see processing). |
| `EgoCam_{C,H}.MP4` | **egocentric** GoPros (HEVC 1920x1080, 29.97 fps) of the two actors, C and H. Not used directly downstream, but needed for syncing and segmenting. |
| `ego_cam_{c,h}.json` | ego intrinsics, **Kannala-Brandt** (`distortion_model: equidistant` = `cv2.fisheye`), `K`, `D`, `image_size` 1920x1080. |
| `cam_1_h264.mp4`, `cam_1_undistorted.mp4` | ad-hoc derivatives, not part of the format (the latter was a truncated, unreadable file in hand_over_test). |

## Capture protocol

- **Sync:** a laptop running BitCodeTimeSync (`multirobo-workspace/BitCodeTimeSync`, 30 codes/s, ArUco-framed
  bit pattern) is shown to every camera. The GoPro embedded timecodes / creation dates are **not** on a shared clock;
  only the visual code is.
- **Session:** actor H covers their ego camera at session **start** and **end** (palm over the lens: the image only
  dims to ~60-80 luma, it does not go black).
- **Takes:** actor C covers their ego camera (fully black) between takes. Frames under a cover are not part of a take.

## Gotchas (verified on hand_over_test, 2026-11-15)

- **Exo videos are stamped 30 fps CFR but really capture ~23.78 fps** (variable, about ±60 ms jitter, drifting by up to
  ~0.3 s over 10 s). The three exo files are frame-locked (same frame count; one line fits all three cams' code
  sightings), so the exo frame index is the master timeline. `bitcode-align` alone mis-fits exo, because its RANSAC
  assumes slope ~1; use `processing_rl/handover/fit_timing.py` on its `--dump-decodes` output.
- In hand_over_test the code was only shown to each exo cam once, near the start (exo frames 211-1826). Exo time after
  that is extrapolated; it was checked visually against the cover gestures at the session end (agreement within ~0.5 s).
  **For future captures, also show the code at the end (closing sync)** so the exo clock can be pinned over the whole session.
- hand_over_test has **9** handover takes (9 C-covers inside the H start/end covers). After the 9th C-cover, C keeps
  covering until H's end cover, so there is no 10th take.
- MaMMA has no fisheye model: videos are undistorted to pinhole first, all at full 1920x1080. Exo output K = npz K
  scaled x1.5 (a rescale of the 1280x720 calibration, not a re-calibration); ego output K = balance-0 estimate.
- Ego cameras: 1920x1080 HEVC 29.97 fps, calibrated at 1920x1080 (no rescale needed).
- World frame (Z-up, floor z=0) is estimated by `fit_floor.py` from MaMMA ma_2d landmarks of take_01: up = robust mean
  feet->head direction of standing people (plane-fitting feet alone was ill-conditioned: the two actors stand in fixed
  spots), floor = their lowest landmarks. The provisional guess (mean camera -y) was within 1.7 deg.
- Host RAM is tight (30 GB, shared with root Isaac Sim jobs): RL MaMMA presets keep SAM2 frames on the GPU and load
  them asynchronously (`processing_rl/mamma_presets/sam2_gpu_video.yaml`), otherwise ma_masks gets OOM-killed (exit 137).
- A seated bystander (white shirt) is visible in cam_2/cam_3, and a third person shows the laptop during sync.

## Derived data

- `RL_Project/<session>_undistorted/take_XX/{cam_1,cam_2,cam_3,EgoCam_C,EgoCam_H}.mp4`: pinhole, synced, one
  frame per exo frame, written at 23.78 fps (ego = nearest frame in display time). `intrinsics_<cam>.json` holds the new K.
- Session timing / take table: `multiagent-data-processing/processing_rl/<session>/work/{timing,takes}.json`.
- MaMMA dataset `rl_hand_over_test` (calib `mamma/configs/examples/calib/rl_hand_over_test.yaml`, out-tag `rl`).
- SMPL-X export: `multiagent-data-processing/processing_rl/export/hand_over_test/take_XX.npz` (actors labelled C / H).
- See `multiagent-data-processing/processing_rl/handover/README.md` for the pipeline and outputs.

## hand_over_test status (2026-11-15)

All 9 takes processed (MaMMA + 3D ID repair, 2 actors) and exported. Npz format matches the 26-7-8 export
(`smplx_pose/betas/transl/joints`) with `actor_names=['C','H']`, `fps`~23.78, `exo_frames`, `display_time_s`.
Identity: consistent with take_01 by body shape + standing spot (C ~(-0.1,-0.1), H ~(1.16,0.5)); the cover gesture
alone mislabelled take_09 because it is mostly cut by the take boundary.
Open: (1) H's feet ~+5.5 cm above the floor in every take while C's are at 0 (floor tilt of ~2 deg along C->H, or a
per-person bias); (2) betas are fit per take, not shared per actor; (3) bottle URDF + trajectory not started
(discussed: multi-view silhouette tracker + hand attachment, ego cams optional); (4) the bystanders are not modelled.
