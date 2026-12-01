#!/bin/bash
# one clip per ego cam spanning take_29 start - 30 frames .. take_33 end + 30 frames (raw ego frames [A, B)), frame-exact by decoded frame index (trim on frame count; checked with verify_cut.py),
# timestamps reset to 0 (setpts) so OpenCV seeking works.
# portable paths: see paths.env.example
: "${RLP_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)}"
[ -f "$RLP_ROOT/paths.env" ] && . "$RLP_ROOT/paths.env"
set -e
R=${RLP_ROOT}/processing_ws/processing_rl/carry_table_4/raw
D=${RLP_ROOT}/processing_ws/processing_rl/egohand/carry_table_4/clips
for spec in C:20680:22810 H:20598:22728 L:20406:22536 R:20547:22677; do
  IFS=: read c A B <<< "$spec"
  ffmpeg -nostdin -y -v error -i $R/EgoCam_$c.MP4 -an -vf "trim=start_frame=$A:end_frame=$B,setpts=PTS-STARTPTS" -c:v libx264 -preset fast -crf 14 -pix_fmt yuv420p $D/EgoCam_${c}_t29_33.mp4
  echo "$c $A $B done"
done
