# Box tracking benchmark — 26-7-8 take 1 (238 frames, 3 cams)

No ground-truth box pose exists, so methods are scored by silhouette IoU in camera views they did NOT use
("held-out"), and by agreement with the full 3-view track (symmetry-aware). "lost" = >25 cm from the 3-view track.
Refined calibration: mamma/configs/examples/calib/multiagent_26_7_8_refined.yaml.

| method | cams used | IoU used | IoU held-out | dpos med/p90 (cm) | drot med/p90 (deg) | acc p95 (m/s^2) | lost % |
|---|---|---|---|---|---|---|---|
| ours, 3 views (reference) | 1,2,3 | 0.938 | – | – | – | 1.9 | – |
| ours, leave-one-out (no cam_1) | 2,3 | 0.715 | 0.567 | 3.4/87.1 | 1.1/7.7 | 2.1 | 37 |
| ours, leave-one-out (no cam_2) | 1,3 | 0.922 | 0.879 | 1.8/3.5 | 8.1/9.0 | 2.5 | 0 |
| ours, leave-one-out (no cam_3) | 1,2 | 0.944 | 0.905 | 0.8/3.0 | 0.7/1.3 | 1.9 | 0 |
| ours, single view (cam_1) | 1 | 0.895 | 0.544 | 11.5/37.3 | 1.9/96.4 | 7.0 | 24 |
| ours, single view (cam_2) | 2 | 0.894 | 0.521 | 12.2/59.0 | 1.2/30.8 | 4.6 | 34 |
| ours, single view (cam_3) | 3 | 0.956 | 0.677 | 11.8/19.8 | 1.5/2.2 | 7.6 | 3 |
| FoundationPose + DA3 depth (cam_1) | 1 | 0.902 | 0.579 | 11.5/23.3 | 4.5/21.1 | 116.3 | 9 |
| FoundationPose + DA3 depth (cam_2) | 2 | 0.883 | 0.393 | 18.6/31.9 | 6.4/17.6 | 157.6 | 23 |
| FoundationPose + DA3 depth (cam_3) | 3 | 0.389 | 0.177 | 69.3/213.4 | 37.1/91.4 | 147.4 | 68 |
| FoundationPose RGB-only track (cam_1) | 1 | 0.522 | 0.090 | 132/262 | 22.5/27.2 | 23.5 | 85 |
| FoundationPose RGB-only track (cam_2) | 2 | 0.933 | 0.602 | 9.9/22.2 | 8.5/13.0 | 18.3 | 6 |
| FoundationPose RGB-only track (cam_3) | 3 | 0.467 | 0.132 | 224/406 | 13.3/21.8 | 27.4 | 82 |

DA3METRIC-LARGE depth vs known geometry (floor plane z=0, tracked box):
- floor: scale 0.92-0.95 (5-8% too near), temporal std 1-3%
- box: median abs error 11-16 cm (p90 21-31 cm), frame-to-frame scale jump p95 4-5% (~15 cm at 3.5 m)

FoundationPose: official docker image, refiner 2023-10-28-18-33-37 / scorer 2024-01-11-20-02-45, register(iter 5) on
frame 0 with the SAM2 box mask, track_one(iter 2); mesh = metric cuboid in uniform sampled box colour.
RGB-only = DA3 depth for frame-0 registration only (FP needs depth for its translation guess), zero depth after.
