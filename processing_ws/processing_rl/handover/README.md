# processing_rl/handover: RL_Project (hand_over_test-format) -> SMPL-X

Parallel to `processing/` (26-7-8 mocap format, unchanged). Format notes: `multiagent-video-data/RL_Project/CLAUDE.md`.
All Python runs in the `mamma` conda env; BitCode runs via `uv` in `BitCodeTimeSync/`.

```bash
RAW=multiagent-video-data/RL_Project/hand_over_test; UND=${RAW}_undistorted
python brightness.py work $RAW/cam_{1,2,3}.mp4 $RAW/EgoCam_{C,H}.MP4                 # per-frame luma (cover detection)
(cd BitCodeTimeSync && uv run bitcode-align $RAW/{cam_1,cam_2,cam_3}.mp4 $RAW/EgoCam_{C,H}.MP4 \
    --window 0 --no-join -o work/alignment.json --dump-decodes work/decodes)        # decodes only; its exo fit is wrong
python fit_timing.py work/decodes work/timing.json         # exo: joint linear fit (~23.78 fps); ego: constant offset
python segment_takes.py work/timing.json work work/takes.json   # H covers = session, C covers = take boundaries
python undistort_split.py $RAW work/takes.json $UND [cam]  # pinhole 1920x1080, synced, one frame per exo frame
python prep_mamma_rl.py $RAW $UND rl_hand_over_test --tag _provisional                 # provisional world
bash ... inference run --cfg ../mamma_presets/upto_2d.yaml ... --out-tag prov (take_01)  # landmarks for the floor
python fit_floor.py <ma_2d/prov/.../take_01> <provisional calib> $RAW work/T_world_ref.npy
python prep_mamma_rl.py $RAW $UND rl_hand_over_test --world work/T_world_ref.npy      # final calib
bash run_take_rl.sh take_XX                                # masks -> 3D ID repair (2 actors, |xy|<2.5 m) -> 2d/3d/vis
python export_take_rl.py take_XX                           # smoothed SMPL-X, actors labelled C / H
```

Timing: the master timeline is the exo frame index (cam_1..3 are frame-locked). `display_s = s*f_exo + o`, and for
ego `display_s = t_ego + offset`. Ego clips use the nearest ego frame. Exo timing is only anchored where the BitCode
was sighted (exo frames 211-1826); outside that range it is extrapolated.
