# 26-7-8 export — two-person box carry, SMPL-X + box, ready for G1 retargeting

One npz per take (`26-7-8/take_XX.npz`, 20 takes), produced by `export_take.py`. World: Z-up, metres (OptiTrack
world rotated Y-up -> Z-up), refined calibration `mamma/configs/examples/calib/multiagent_26_7_8_refined.yaml`. 30 fps.

| key | shape | meaning |
|---|---|---|
| smplx_pose | (2, N, 165) | axis-angle: global 3, body 63, jaw 3, leye 3, reye 3, lhand 45, rhand 45 |
| smplx_betas | (2, 16) | SMPL-X **locked-head neutral**, 16 betas, `flat_hand_mean=False`, `use_pca=False` |
| smplx_transl | (2, N, 3) | SMPL-X transl |
| joints | (2, N, 127, 3) | SMPL-X joints recomputed from the exported (smoothed) params |
| actor_names | (2,) | actor0_taller (~1.80 m), actor1_shorter (~1.72 m) — consistent across all takes |
| box_pos, box_quat_wxyz | (N,3), (N,4) | box centre pose (cuboid frame: origin at centre, x = long side) |
| box_half_extents | (3,) | 0.2333, 0.1677, 0.1074 m |
| box_mass_kg | () | 1.5 (placeholder, unmeasured) |
| box_rest | (N,) | frames where the box rests on the floor (pinned to z=0 there) |

Pipeline: MaMMA (CVPR 2026) with 3D ID repair + mask completion (`v2`), extrinsics refined by bundle adjustment on
body landmarks, box = multi-view silhouette tracker (`object_track/`), human smoothing = Hampel + Savitzky-Golay.
Known caveats: actor0 has residual 4-7 cm/frame jitter in takes 09 and 19; in takes 11-20 the box rests on its long
side (W vertical); hands penetrate the box by >2 cm in up to ~25-40% of carry frames for some hands (no contact term yet).
Body model needed to consume: `mamma/data/body_models/smplx_locked_head/smplx/SMPLX_NEUTRAL.npz`.
