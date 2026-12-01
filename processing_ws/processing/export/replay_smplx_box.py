"""Sanity replay: the exported (pre-retargeting) SMPL-X actors + box, rendered kinematically, with hand-box contact metrics.

Per frame and actor: palm signed distance to the box (mean of wrist + 4 MCP joints, as in object_track/eval_contact.py;
negative = inside), and the deepest body-vertex penetration into the box. Summary over carry frames (~box_rest).

Usage (mamma env): python replay_smplx_box.py take_01 [--out out.mp4] [--every 1]
"""
import os as _rlp_os  # portable paths: see paths.env.example
_RLP_ROOT = _rlp_os.environ.get('RLP_ROOT') or _rlp_os.path.normpath(_rlp_os.path.join(_rlp_os.path.dirname(_rlp_os.path.abspath(__file__)), '../../..'))
import argparse, os, subprocess, sys, numpy as np, torch
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
import pyrender, trimesh
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation as Rot

M = f'{_RLP_ROOT}/mamma'
P = f'{_RLP_ROOT}/processing_ws/processing'
sys.path.insert(0, f'{M}/optimization')
from utils_smplx import get_smplx_models, get_smplx_forward

PALM = {'L': [20, 25, 28, 31, 34], 'R': [21, 40, 43, 46, 49]}
COL = [(0.35, 0.55, 0.9, 1.0), (0.9, 0.45, 0.35, 1.0)]


def box_local(x, p, R):  # x (..., 3) world -> box frame
    return (x - p) @ R


def sdf(xl, he):
    dq = np.abs(xl) - he
    return np.linalg.norm(np.maximum(dq, 0), axis=-1) + np.minimum(dq.max(-1), 0)


def look_at(eye, tgt):
    f = tgt - eye; f /= np.linalg.norm(f); r = np.cross(f, [0, 0, 1]); r /= np.linalg.norm(r); u = np.cross(r, f)
    T = np.eye(4); T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = r, u, -f, eye
    return T


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('take'); ap.add_argument('--out', default=None); ap.add_argument('--every', type=int, default=1)
    a = ap.parse_args()
    d = np.load(f'{P}/export/26-7-8/{a.take}.npz')
    N, he = d['smplx_pose'].shape[1], d['box_half_extents'].astype(np.float64)
    bp, bR = d['box_pos'].astype(np.float64), Rot.from_quat(d['box_quat_wxyz'][:, [1, 2, 3, 0]]).as_matrix()
    carry = ~d['box_rest']
    models = get_smplx_models(f'{M}/data/body_models/smplx_locked_head', 16, n_people=1, device='cuda')[0]
    V, J = [], []
    for b in range(2):
        with torch.no_grad():
            o = get_smplx_forward(torch.tensor(d['smplx_pose'][b], device='cuda'), torch.tensor(np.tile(d['smplx_betas'][b], (N, 1)), device='cuda'),
                                  torch.tensor(d['smplx_transl'][b], device='cuda'), 'neutral', models)
        V.append(o.vertices.cpu().numpy()); J.append(o.joints.cpu().numpy())
        assert np.abs(J[-1] - d['joints'][b]).max() < 1e-3
    faces = models.faces if hasattr(models, 'faces') else models['neutral'].faces
    # ---- metrics
    lines = []
    palm = np.zeros((2, 2, N)); pen = np.zeros((2, N))
    for b in range(2):
        for k, (h, idx) in enumerate(PALM.items()):
            palm[b, k] = sdf(np.einsum('ni,nij->nj', J[b][:, idx].mean(1) - bp, bR), he)
        pen[b] = -np.minimum(np.stack([sdf(box_local(V[b][f], bp[f], bR[f]), he).min() for f in range(N)]), 0)
    best = palm.min(1)  # closest hand per actor
    lines.append(f'{a.take}: {N} frames, carry frames {carry.sum()}')
    for b in range(2):
        for k, h in enumerate(PALM):
            s = palm[b, k, carry]
            lines.append(f'  actor{b} {h} palm sdf (carry): median {np.median(s) * 100:+.1f} cm, p10/p90 {np.percentile(s, 10) * 100:+.1f}/{np.percentile(s, 90) * 100:+.1f}, '
                         f'|d|<3cm {np.mean(np.abs(s) < 0.03) * 100:.0f}%, inside>2cm {np.mean(s < -0.02) * 100:.0f}%, >5cm off {np.mean(s > 0.05) * 100:.0f}%')
        p = pen[b, carry]
        lines.append(f'  actor{b} body penetration (carry): max {p.max() * 100:.1f} cm, frames >2cm {np.mean(p > 0.02) * 100:.0f}% | '
                     f'no hand within 3 cm: {np.mean(np.abs(best[b, carry]) > 0.03) * 100:.0f}% of carry frames')
    print('\n'.join(lines))
    if not a.out:
        return
    # ---- render: two views
    W, H = 640, 480
    r = pyrender.OffscreenRenderer(W, H)
    c = bp[carry].mean(0) if carry.any() else bp.mean(0); c[2] = 0.7
    cams = [look_at(c + np.array([0.0, -2.6, 0.9]), c), look_at(c + np.array([2.0, -1.2, 1.6]), c)]  # fixed views
    box_mesh = trimesh.creation.box(extents=2 * he); box_mesh.visual.face_colors = [210, 170, 90, 255]
    floor = trimesh.creation.box(extents=[60, 60, 0.01]); floor.visual.face_colors = [200, 200, 200, 255]
    try:
        font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 16)
    except OSError:
        font = ImageFont.load_default()
    tmp = f'/tmp/replay_{a.take}'; os.makedirs(tmp, exist_ok=True)
    fr = 0
    for f in range(0, N, a.every):
        sc = pyrender.Scene(bg_color=[1, 1, 1, 1], ambient_light=[0.35] * 3)
        Tf = np.eye(4); Tf[2, 3] = -0.005; sc.add(pyrender.Mesh.from_trimesh(floor, smooth=False), pose=Tf)
        Tb = np.eye(4); Tb[:3, :3], Tb[:3, 3] = bR[f], bp[f]; sc.add(pyrender.Mesh.from_trimesh(box_mesh, smooth=False), pose=Tb)
        for b in range(2):
            mat = pyrender.MetallicRoughnessMaterial(baseColorFactor=COL[b], metallicFactor=0.0, roughnessFactor=0.8)
            sc.add(pyrender.Mesh.from_trimesh(trimesh.Trimesh(V[b][f], faces, process=False), material=mat))
        sc.add(pyrender.DirectionalLight(intensity=3.0), pose=look_at(c + np.array([1.0, -2.0, 4.0]), c))
        imgs = []
        for T in cams + [look_at(bp[f] + np.array([0.25, -0.9, 0.55]), bp[f])]:  # last: close-up following the box
            cn = sc.add(pyrender.PerspectiveCamera(yfov=np.radians(45)), pose=T)
            imgs.append(r.render(sc)[0]); sc.remove_node(cn)
        im = Image.fromarray(np.concatenate(imgs, 1)); dr = ImageDraw.Draw(im)
        dr.rectangle((0, 0, im.size[0], 74), fill=(255, 255, 255))
        txt = (f'{a.take}  frame {f}/{N - 1}  {"CARRY" if carry[f] else "rest"}   raw SMPL-X + box (no retargeting)\n'
               + '\n'.join(f'actor{b} ({"blue" if b == 0 else "red"}): palm-to-box L {palm[b, 0, f] * 100:+.1f} cm  R {palm[b, 1, f] * 100:+.1f} cm  (- = inside)   deepest penetration {pen[b, f] * 100:.1f} cm' for b in range(2)))
        dr.multiline_text((10, 8), txt, fill=(0, 0, 0), font=font)
        im.save(f'{tmp}/{fr:05d}.png'); fr += 1
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(30 // a.every), '-i', f'{tmp}/%05d.png', '-pix_fmt', 'yuv420p', '-vcodec', 'libx264', a.out], check=True)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
