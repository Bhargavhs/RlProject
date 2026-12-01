"""Per-frame mean luma (64x36 gray) for each video -> brightness_<name>.npy"""
import subprocess, sys, numpy as np
from pathlib import Path
for f in sys.argv[2:]:
    out = Path(sys.argv[1]) / f'brightness_{Path(f).stem}.npy'
    if out.exists(): continue
    raw = subprocess.run(['ffmpeg','-v','error','-i',f,'-vf','scale=64:36','-pix_fmt','gray','-f','rawvideo','-'],
                         capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.uint8).reshape(-1, 36, 64)
    np.save(out, np.stack([a.mean((1, 2)), a.std((1, 2))], 1)); print(f, len(a))
