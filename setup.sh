#!/usr/bin/env bash
# One-time setup after cloning:  ./setup.sh
# Fetches the pinned upstream repos, installs this project's configs into them, and generates the MaMMA presets.
# Environments (MaMMA conda env, GMR/SuperMimic uv envs) and model weights are separate steps: see README.md.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); cd "$ROOT"
[ -f paths.env ] || { cp paths.env.example paths.env; echo "created paths.env: edit it for your machine"; }

echo "== submodules (mjlab_research is private: needs access to HybridRobotics/mjlab_research)"
git submodule update --init --recursive || echo "!! some submodules failed to fetch (check access), continuing"

echo "== MaMMA: robot_carry_test calibration + capture config"
if [ -d mamma/configs/examples ]; then
  for f in configs/mamma/calib/*.yaml configs/mamma/captures/*.json; do
    d=mamma/configs/examples/$(basename "$(dirname "$f")")/$(basename "$f")
    [ -e "$d" ] || cp "$f" "$d"
  done
fi

echo "== GMR: SMPL-X body models (shared with MaMMA's locked-head SMPL-X)"
if [ -d GMR/assets ] && [ ! -e GMR/assets/body_models ]; then
  ln -s "$ROOT/mamma/data/body_models/smplx_locked_head" GMR/assets/body_models
fi

echo "== MaMMA presets from templates"
find processing_ws -name '*.yaml.in' -print0 | while IFS= read -r -d '' t; do
  sed "s#@RLP_ROOT@#$ROOT#g" "$t" > "${t%.in}"
done

echo "done. Next: README.md -> Environments."
