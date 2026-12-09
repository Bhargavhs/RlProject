"""Render the tracker rollout with the real G1 MuJoCo model (the same g1.xml mjlab/viser use), offscreen to MP4.
Scene per take: the two simulated G1s (C orange-tinted, H blue-tinted), their reference poses as translucent
ghosts, and the x3 (reference path, not simulated). Run in the supermimic env:
  cd supermimic && MUJOCO_GL=egl uv run python ../tools/render_g1_carry.py --takes 01 05
"""
import argparse, glob, json, os, subprocess, numpy as np, mujoco
from PIL import Image, ImageDraw, ImageFont

R = os.path.dirname(os.path.abspath(__file__)) + '/..'
G1_XML = f'{R}/mjlab_research/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml'
MOT = os.environ.get('RC_MOTION_DIR', f'{R}/data/robot_carry_motions')   # sessions without take_XX_x3.npz render robots only
MESH = os.environ.get('RLP_SSD', '/media/bhargav/Extreme SSD') + '/object_scans/x3_robot/x3_v2_robot_lowpoly.obj'   # metres, object frame
ap = argparse.ArgumentParser(); ap.add_argument('--takes', nargs='*', default=None); ap.add_argument('--qpos', default=f'{MOT}/tracker_v2_qpos.npz')
ap.add_argument('--out', default=f'{R}/data/robot_carry_renders'); ap.add_argument('--w', type=int, default=1280); ap.add_argument('--h', type=int, default=720)
ap.add_argument('--fps', type=int, default=25); ap.add_argument('--no_ghost', action='store_true')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
Q = np.load(a.qpos); clips = list(Q['clips']); sim_names = list(Q['joint_names'])
TINT = {'C': (1.0, 0.62, 0.35), 'H': (0.45, 0.68, 1.0)}


def build(scale):
    s = mujoco.MjSpec()
    s.compiler.degree = False
    s.visual.headlight.ambient = [0.35, 0.35, 0.35]; s.visual.headlight.diffuse = [0.5, 0.5, 0.5]
    s.visual.global_.offwidth = a.w; s.visual.global_.offheight = a.h
    s.visual.quality.shadowsize = 4096
    tex = s.add_texture(name='grid', type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                        rgb1=[0.9, 0.91, 0.92], rgb2=[0.83, 0.85, 0.87], width=512, height=512, mark=mujoco.mjtMark.mjMARK_EDGE, markrgb=[0.6, 0.62, 0.65])
    s.add_texture(name='sky', type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[0.95, 0.96, 0.98], rgb2=[0.75, 0.8, 0.88], width=512, height=3072)
    m = s.add_material(name='grid', texrepeat=[2, 2], texuniform=True, reflectance=0.0); m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = 'grid'
    s.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], material='grid')
    s.worldbody.add_light(pos=[1.5, -1.5, 4], dir=[-0.3, 0.3, -1], diffuse=[0.7, 0.7, 0.7], castshadow=True)
    for tag in ('C', 'H', 'gC', 'gH'):
        g = mujoco.MjSpec.from_file(G1_XML)
        f = s.worldbody.add_frame()
        f.attach_body(g.body('pelvis'), f'{tag}_', '')
    if scale is None: return finish(s)
    V, F = [], []
    for l in open(MESH):
        if l.startswith('v '): V.append([float(x) for x in l.split()[1:4]])
        elif l.startswith('f '): F.append([int(x.split('/')[0]) - 1 for x in l.split()[1:4]])
    v = np.array(V) * scale
    s.add_mesh(name='x3', uservert=v.ravel().tolist(), userface=np.array(F).ravel().tolist())
    b = s.worldbody.add_body(name='x3', mocap=True)
    b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname='x3', rgba=[0.32, 0.34, 0.38, 1], contype=0, conaffinity=0, group=2)
    return finish(s)


def finish(s):
    model = s.compile()
    for gi in range(model.ngeom):          # tint / ghost the robots by body-name prefix
        bn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[gi]) or ''
        tag = bn.split('_')[0]
        if tag in ('C', 'H', 'gC', 'gH') and model.geom_group[gi] == 2:
            base = model.mat_rgba[model.geom_matid[gi]][:3] if model.geom_matid[gi] >= 0 else model.geom_rgba[gi][:3]
            t = np.array(TINT[tag[-1]])
            model.geom_matid[gi] = -1
            if tag in ('C', 'H'): model.geom_rgba[gi] = [*(0.55 * base + 0.45 * base.mean() * t * 1.3).clip(0, 1), 1]
            else: model.geom_rgba[gi] = [*t, 0.0 if a.no_ghost else 0.22]
    return model


def qadr(model, tag, names):
    fj = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f'{tag}_floating_base_joint')]
    return fj, np.array([model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f'{tag}_{n}')] for n in names])


font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 22) if os.path.exists('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') else ImageFont.load_default()
takes = a.takes or sorted({c[5:7] for c in clips})
ev_json = {}
for tk in takes:
    xf = f'{MOT}/take_{tk}_x3.npz'
    X = np.load(xf, allow_pickle=True) if os.path.exists(xf) else None; scale = float(X['root_scale']) if X is not None else None
    model = build(scale); data = mujoco.MjData(model)
    sl = {p: clips.index(f'take_{tk}_{p}') for p in 'CH'}
    ref = {p: np.load(f'{MOT}/take_{tk}_{p}.npz') for p in 'CH'}
    adr = {}
    for p in 'CH':
        adr[p] = qadr(model, p, sim_names); adr['g' + p] = qadr(model, 'g' + p, list(ref[p]['joint_names']))
    T = int(Q['lens'][sl['C']]) - 2
    alive = {p: int(Q['steps'][sl[p]]) for p in 'CH'}
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE; cam.distance = 3.1; cam.elevation = -14
    opt = mujoco.MjvOption(); opt.geomgroup[:] = [0, 0, 1, 0, 0, 0]; opt.geomgroup[0] = 1
    rnd = mujoco.Renderer(model, a.h, a.w)
    # camera looks at the pair's mean position, azimuth perpendicular to the C->H line (smoothed)
    pc = Q['qpos'][:T, sl['C'], :3]; ph = Q['qpos'][:T, sl['H'], :3]
    mid = (pc + ph) / 2; d = (ph - pc)[:, :2].mean(0); az = np.degrees(np.arctan2(d[1], d[0])) - 90
    k = np.ones(51) / 51; mid_s = np.stack([np.convolve(np.pad(mid[:, i], 25, mode='edge'), k, 'valid') for i in range(3)], 1)
    ev = {}
    if X is not None:
        ev = {kk: int(X[kk]) for kk in ('liftoff', 'setdown')}; ev['grasp'] = int(np.min(X['grasp_onset'])); ev['release'] = int(np.max(X['release']))
    out = f'{a.out}/take_{tk}.mp4'
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{a.w}x{a.h}', '-r', str(a.fps), '-i', '-',
                           '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23', '-preset', 'medium', '-movflags', '+faststart', out], stdin=subprocess.PIPE)
    stride = max(1, round(50 / a.fps))
    for t in range(0, T, stride):
        data.qpos[:] = 0
        for p in 'CH':
            fj, ja = adr[p]; q = Q['qpos'][min(t, alive[p] - 1), sl[p]]
            if t >= alive[p]: q = q.copy(); q[2] = -10       # fell / terminated: hide below floor
            data.qpos[fj:fj + 7] = q[:7]; data.qpos[ja] = q[7:]
            fj, ja = adr['g' + p]; r = ref[p]; tr = min(t + 1, len(r['joint_pos']) - 1)   # sim step t tracks ref frame t+1
            data.qpos[fj:fj + 3] = r['root_pos_w'][tr]; data.qpos[fj + 3:fj + 7] = r['root_quat_w'][tr]; data.qpos[ja] = r['joint_pos'][tr]
        if X is not None:
            tx = min(t + 1, len(X['pos_w']) - 1)
            data.mocap_pos[0] = X['pos_w'][tx]; data.mocap_quat[0] = X['quat_w'][tx]
        mujoco.mj_kinematics(model, data)
        cam.lookat[:] = [mid_s[t, 0], mid_s[t, 1], 0.6]; cam.azimuth = az
        rnd.update_scene(data, cam, opt); img = Image.fromarray(rnd.render())
        dr = ImageDraw.Draw(img)
        phase = '' if not ev else 'approach' if t < ev['grasp'] else 'grasped' if t < ev['liftoff'] else 'carrying' if t < ev['setdown'] else 'placed' if t < ev['release'] else 'released'
        dr.text((24, 18), f'take_{tk}   t = {t / 50:5.2f} s   {phase}', fill=(30, 30, 35), font=font)
        dr.text((24, 48), 'solid: SuperMimic tracker (sim)   ghost: reference' + ('   x3: reference path' if X is not None else ''), fill=(80, 80, 90), font=font)
        ff.stdin.write(np.asarray(img).tobytes())
    ff.stdin.close(); ff.wait(); rnd.close()
    ev_json[tk] = dict(ev, frames=T, fell={p: alive[p] < T for p in 'CH'})
    print(out, T, ev_json[tk], flush=True)
json.dump(ev_json, open(f'{a.out}/index.json', 'w'), indent=1)
