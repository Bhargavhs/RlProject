#!/bin/bash
# make a .gif next to every render .mp4 in the given folders that doesn't have one (960 px wide, 15 fps, palette)
for d in "$@"; do for f in "$d"/*.mp4; do
  g="${f%.mp4}.gif"; [ -f "$g" ] && continue
  ffmpeg -v error -y -i "$f" -vf "fps=15,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer" "$g"
done; done
