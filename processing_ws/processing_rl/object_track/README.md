# processing_rl/object_track: bottle 6-DoF trajectory + table pose (RL_Project hand_over_test)

Inputs: undistorted synced takes (`RL_Project/hand_over_test_undistorted/take_XX/cam_{1,2,3}.mp4`, 1920x1080 pinhole),
calib `mamma/configs/examples/calib/rl_hand_over_test.yaml` (same world as the SMPL-X export: Z-up, floor z=0),
MaMMA actor masks (`mamma/output/ma_masks/rl/...`), SMPL-X export (`processing_rl/export/hand_over_test/take_XX.npz`;
one export frame per video frame), meshes in `processing_rl/object_scans/{bottle,table}/`. Env: `conda activate mamma`.

```bash
bash run_bottle.sh take_03 take_01 ...      # bottle, all stages
# table (after the bottle of that take); cwd mamma/segmentation for the SAM2 config:
(cd ../../../mamma/segmentation && PYTHONPATH=$PWD/../../multiagent-data-processing/processing_rl/object_track \
   python .../object_track/fit_table.py take_03 [--init take_03])
python render_bottle.py take_XX             # overlay video (adds the table if table_pose.npz exists)
```

Bottle stages (`run_bottle.sh`):
1. `detect_bottle.py`: teal colour blobs, triangulated across cams (rays meet < 6 cm, near the actors), Viterbi over time
   -> rough 3D centre + fixed per-cam crops.
2. `track_bottle.py --masks colour`: per-frame 5-DoF fit (centre + axis; spin about the axis is unobservable) of the
   axisymmetric bottle profile's convex-hull silhouette to the colour masks, occlusion-aware (actor pixels = unknown).
3. `bottle_sam2.py`: SAM2 video masks on the crops, box-prompted every ~12 frames where stage 2 agrees with the colour
   mask and no actor overlaps the bottle (colour masks are spotty under shading; SAM2 ones are clean).
4. `track_bottle.py --masks sam2`: same fit on the SAM2 masks.
5. `refine_bottle.py`: linear least squares on centre/axis (data weighted by multi-view IoU; single-view frames x0.05;
   accel prior). Pass 1 (data + smoothness) gives the holder labels: palm-to-surface distance with hysteresis (on < 6 cm,
   off > 10 cm); moving but unlabelled frames go to the nearest actor; a gap between C and H holds is a handover (both).
   Pass 2: unheld = resting segments are locked, upright at floor / table height, base snapped to the floor or the
   fitted table top (session_table_pose.npz); single-holder segments pull low-confidence frames onto the pose rigidly
   attached to the holding SMPL-X hand, ramped in/out over 8 frames at grasp / release.
6. `render_bottle.py`: `processing_rl/renders/take_XX_bottle_track.mp4`.

Output `take_XX/bottle_traj.npz`: `pos` (N,3) mesh origin = bottle base centre, `quat_wxyz` (N,4), `T_world_obj` (N,4,4)
(object frame = mesh frame of `teal_bottle_meters.obj`: metres, +z base->lid), `iou` (N,3), `holder` (N,) -1 none /
0 C / 1 H / 2 both, `holder_hand` (N,2) -1 / 0 left / 1 right per actor, `rest`, `conf`, `fps`, `exo_frames`,
`centre`, `axis`, `palm_surface_dist` (2 actors, 2 hands, N). Spin about the axis is not observed (kept continuous;
the carry loop orientation is arbitrary).

Metrics per take: `SUMMARY.md` (`python summarize.py take_0{1..9}`).

Table (`fit_table.py`, model in `table_common.py`): one static floor-resting pose per take: x, y, yaw plus `dh`, the
telescoping top offset (the table was used lowered: top ~0.74 m vs 0.832 m in the mesh). Masks: SAM2 image predictor
(first round prompted by a point on the top next to the resting bottle, then by the rendered table box/parts), fit =
occlusion-aware silhouette IoU of the union of per-part convex hulls, coarse-to-fine pixel tolerance (8 -> 4 -> 2 px
at half res). Object frame: `table.obj` (Y-up) rotated +90 deg about x -> +x long side, +y depth, +z up, origin mesh
origin (floor level). Output `take_XX/table_pose.npz`: `T_world_obj`, `dh`, `iou` (per cam, plain), `iou_tol2px`.
The table is static over the session (single-take fits of take_01 / take_03 agree within 1.4 cm / 0.7 deg; resting
bottle bases sit 0-2 cm above the fitted top in every take), so it is fitted once jointly on all takes
(`fit_table.py take_01 ... take_09 --init take_03 --K 4`) -> `session_table_pose.npz`, copied into every take.
