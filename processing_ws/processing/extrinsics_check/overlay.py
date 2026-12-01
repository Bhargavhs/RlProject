"""Ad-hoc: draw mocap floor grid (Y=0, Y-up world) + other camera centers in each view.
T_world_cam = T_world_marker @ T_marker_sensor (identity assignment, no axis flip)."""
import sys, cv2, numpy as np
sys.argv = sys.argv[:1] + ['1']
exec(open('search_conventions.py').read().split('Tm = mocap_poses()')[0])
Tm = mocap_poses()
Ems = {c: np.load(f'{ROOT}/cam{c}_eyehand.npz')['T_marker_sensor'] for c in (1, 2, 3)}
Ky = {int(k[-1]): v['intrinsics'] for k, v in yaml.safe_load(open(f'{DATA}/mocap_eyehand_cam123_extrinsics.yml'))['cameras'].items()}
K = {c: np.array([[Ky[c][0], 0, Ky[c][2]], [0, Ky[c][1], Ky[c][3]], [0, 0, 1]]) for c in Ky}
T = {c: Tm[c] @ Ems[c] for c in (1, 2, 3)}
for c in (1, 2, 3):
    R = T[c][:3, :3]; print(f'cam{c} pos {T[c][:3,3].round(3)}  optical axis(z) in world {R[:,2].round(2)}  x {R[:,0].round(2)}  y {R[:,1].round(2)}')
def proj(c, X):
    Xc = (X - T[c][:3, 3]) @ T[c][:3, :3]; ok = Xc[:, 2] > 0.1
    u = Xc @ K[c].T; return u[:, :2] / u[:, 2:], ok
tiles = []
for c in (1, 2, 3):
    im = frames(c, [0])[0]
    for a in np.arange(-4, 4.01, 0.5):
        for X in (np.c_[np.full(50, a), np.zeros(50), np.linspace(-4, 4, 50)], np.c_[np.linspace(-4, 4, 50), np.zeros(50), np.full(50, a)]):
            u, ok = proj(c, X)
            for k in range(49):
                if ok[k] and ok[k+1] and np.abs(u[k:k+2]).max() < 5000:
                    cv2.line(im, tuple(u[k].astype(int)), tuple(u[k+1].astype(int)), (0, 255, 255), 2)
    u, ok = proj(c, np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.]]))
    for k, col in zip((1, 2, 3), ((0, 0, 255), (0, 255, 0), (255, 0, 0))):
        if ok[0] and ok[k]: cv2.line(im, tuple(u[0].astype(int)), tuple(u[k].astype(int)), col, 5)
    for o in (1, 2, 3):
        if o == c: continue
        u, ok = proj(c, T[o][:3, 3][None])
        if ok[0]:
            cv2.circle(im, tuple(u[0].astype(int)), 20, (255, 0, 255), 5); cv2.putText(im, f'cam{o}', tuple(u[0].astype(int) + 25), 0, 1.5, (255, 0, 255), 4)
        else: print(f'cam{o} behind cam{c}')
    cv2.putText(im, f'video cam_{c}', (20, 60), 0, 2, (0, 255, 0), 4)
    tiles.append(cv2.resize(im, (640, 360)))
cv2.imwrite('/tmp/claude-1012/-home-justin-Documents-CISL-Projects-multirobo-workspace/d10fb405-d31c-4168-ac41-ff9bc08b9bc4/scratchpad/orb/overlay_csv_identity.png', np.hstack(tiles))
