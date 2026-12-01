# processing_ws: capture processing

The multi-agent motion-capture pipelines that produce the reference motions
(stage 1 of the top-level README). This is the live, runnable copy. Paths come
from `RLP_ROOT` / `RLP_SSD` / `RLP_MAMMA_PY` (see `../paths.env.example`).
Outputs (exports, masks, renders, `work/` dirs) are written next to the scripts
and are git-ignored.

## What is here

| Path | Pipeline |
|---|---|
| `processing_rl/` | RL_Project captures. 2-agent sessions (`hand_over_test` -> `handover/`, `carry_table_test` -> `carry_table/`, `new_hand_over_test` -> `new_handover/`) and the 4-agent session (`carry_table_4` -> `carry_table_4/`, incl. `assoc/` identity association and `tools/`). Also `egohand/` (egocentric hand pose -> Inspire hand), `object_track/` (bottle/table tracking), `mamma_presets/`. Start with `processing_rl/PROCESSING_CHECKLIST.md` and each `SESSION_NOTES.md`. |
| `processing/` | Older 26-7-8 pipeline (box carry). `processing_rl` imports from it (`id_repair`, `extrinsics_refine`, `object_mesh`, ...). |
| `RL_Project_FORMAT.md` | Capture-format doc (copy of `multiagent-video-data/RL_Project/CLAUDE.md`). |

## Where the data lives

- Raw captures: `$RLP_SSD/RL_Project/`
- Outputs: next to the scripts, e.g. `processing_rl/export/<session>/take_XX.npz`.

