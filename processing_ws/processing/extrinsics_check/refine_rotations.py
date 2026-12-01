"""Ad-hoc: keep mocap positions, solve per-camera right-multiplied rotation correction
T_world_cam = T_world_marker @ T_marker_sensor @ [R_corr | 0] by minimizing robust Sampson error.
Tries all cam<->rigid-body assignments and cam1 init = identity / rotfix(-13.5,-49.14,-0.35 deg)."""
import sys, itertools, numpy as np, cv2
from scipy.optimize import least_squares
src = open('search_conventions.py').read().split('def score(T)')[0]
exec(src)
from scipy.spatial.transform import Rotation as Rot
# ceiling: unconstrained RANSAC F inlier fraction on the same putative matches
for (i, j), (p1, p2) in M.items():
    F, m = cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC, 3.0, 0.999)
    print(f'ceiling {i}{j}: {m.mean()*100:.1f}% inliers (free F, 3px)')
ROTFIX = np.radians([-13.5, -49.14, -0.35])

def build(x, assign):
    T = {}
    for k, (c, rb) in enumerate(zip((1, 2, 3), assign)):
        Rc = np.eye(4); Rc[:3, :3] = Rot.from_rotvec(x[3*k:3*k+3]).as_matrix()
        T[c] = Tm[rb] @ Ems[rb] @ Rc
    return T
def resid(x, assign):
    T = build(x, assign); r = []
    for (i, j), (p1, p2) in M.items():
        R = T[j][:3, :3].T @ T[i][:3, :3]; t = T[j][:3, :3].T @ (T[i][:3, 3] - T[j][:3, 3])
        F = np.linalg.inv(K[j]).T @ skew(t) @ R @ np.linalg.inv(K[i]); r.append(sampson(F, p1, p2))
    return np.concatenate(r)
out = []
for assign in itertools.permutations((1, 2, 3)):
    for init in ('identity', 'rotfix'):
        best = None
        for trial in range(6):  # a few random restarts around the init
            x0 = np.zeros(9)
            if init == 'rotfix': x0[0:3] = ROTFIX
            if trial: x0 += np.random.default_rng(trial).normal(0, np.radians(10), 9)
            sol = least_squares(resid, x0, args=(assign,), loss='cauchy', f_scale=2.0, x_scale=0.1)
            if best is None or sol.cost < best.cost: best = sol
        T = build(best.x, assign); e = resid(best.x, assign); n = np.cumsum([0] + [len(M[k][0]) for k in M])
        frac = [np.mean(e[n[a]:n[a+1]] < 3) for a in range(3)]
        ang = [np.degrees(np.linalg.norm(best.x[3*k:3*k+3])) for k in range(3)]
        out.append((np.mean(frac), assign, init, frac, ang, best.x))
out.sort(key=lambda o: -o[0])
for o in out:
    print(f'inl={o[0]*100:5.1f}% assign={o[1]} init={o[2]:8s} pairs(12,13,23)={[round(f*100,1) for f in o[3]]} '
          f'|corr| deg cam1,2,3={[round(a,1) for a in o[4]]} cam1 rotvec deg={np.degrees(o[5][:3]).round(2)}')
np.save('best_corrections.npy', out[0][5])
