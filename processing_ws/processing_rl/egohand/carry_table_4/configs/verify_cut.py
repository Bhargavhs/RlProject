"""Frame-exactness check: clip frame k vs raw frames A+k-1, A+k, A+k+1 (mean abs diff; the middle must be ~0, the others larger).
python verify_cut.py <raw.MP4> <clip.mp4> A k"""
import subprocess, sys, numpy as np, cv2
raw, clip, A, k = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
def grab(v, n):
    out = subprocess.run(['ffmpeg', '-v', 'error', '-i', v, '-vf', f"select='eq(n\\,{n})'", '-vsync', '0', '-frames:v', '1',
                          '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], capture_output=True).stdout
    return np.frombuffer(out, np.uint8).reshape(1080, 1920).astype(np.float32)
c = grab(clip, k)
raws = {}
out = subprocess.run(['ffmpeg', '-v', 'error', '-i', raw, '-vf', f"select='between(n\\,{A+k-1}\\,{A+k+1})'", '-vsync', '0',
                      '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], capture_output=True).stdout
R = np.frombuffer(out, np.uint8).reshape(-1, 1080, 1920).astype(np.float32)
print(clip.split('/')[-1], 'k', k, 'MAD vs raw A+k-1, A+k, A+k+1:', [round(float(np.abs(c - r).mean()), 2) for r in R])
