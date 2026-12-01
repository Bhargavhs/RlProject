New HOI data to train on: two-person box carry, captured multi-view and reconstructed
(MaMMA SMPL-X + multi-view box tracker). Please retarget it to G1 and start SuperMimic HOI training.

Data: /home/bhargav/MS/RlProject/processing_ws/processing/export/26-7-8/take_XX.npz
Format doc: /home/bhargav/MS/RlProject/processing_ws/processing/export/README.md
- Use 19 takes: take_01..take_20 EXCEPT take_09 (actor0 body jitter ~3x LAFAN walk clips; excluded).
- 30 fps, world Z-up metres, floor at z=0 (box rests on the floor at start/end of every take).
- TWO humans per take: smplx_pose (2,N,165) axis-angle [global 3 | body 63 | jaw 3 | leye 3 | reye 3 | lhand 45 | rhand 45],
  smplx_betas (2,16), smplx_transl (2,N,3), joints (2,N,127,3) (SMPL-X joint order, already FK'd).
  actor_names = ['actor0_taller' (~1.80 m), 'actor1_shorter' (~1.72 m)].
  Model: SMPL-X neutral, locked head, 16 betas, flat_hand_mean=False, use_pca=False;
  model files: /home/bhargav/MS/RlProject/mamma/data/body_models/smplx_locked_head
  (the `joints` array is enough if the retargeter works from keypoints).
- Box: box_pos (N,3), box_quat_wxyz (N,4), box_half_extents = (0.2333, 0.1677, 0.1074) m (x long, y short, z up at rest),
  box_mass_kg = 1.5 (placeholder), box_rest (N,) bool. Mesh/spec:
  /home/bhargav/MS/RlProject/processing_ws/processing/object_mesh/box_26-7-8/{box_spec.json,box.obj}
- Quality notes: palms are typically a few cm from the box surface, with >2 cm hand-box penetration in up to ~25-42% of
  carry frames on some takes (box track not contact-refined yet). Take 19 actor0 has a couple of short spikes (~4.7 s, ~8.5 s).

Known code change needed: .worktrees/hoi/supermimic/env.py hardcodes BOX_HALF_EXTENTS = (0.15, 0.16, 0.18) and asserts
equality with the motion file; it must take the new half extents (ideally from the motion file).

Open design question for you to decide/report: this data has two people carrying one box. Current HOI setup is one G1.
Options: (a) one G1 per actor, each tracking its own human with the box reference (the other carrier absent, so the box
support is only one-sided), or (b) two G1s in the same env sharing one box. Pick what fits the codebase, explain the choice,
start with a single take (e.g. take_01) before scaling to all 19. Don't kill other users' GPU jobs.

BEFORE IMPLEMENTING: research how multi-agent / multi-person (and multi-person + object) retargeting and imitation papers
handle this (e.g. two humans -> two robots, shared-object collaborative carry, interaction-preserving retargeting such as
interaction-graph / contact-preserving methods, multi-character physics imitation). Summarize the relevant approaches and
how they'd map onto SuperMimic, recommend one, and report back to the user before writing the retargeting/training code.
