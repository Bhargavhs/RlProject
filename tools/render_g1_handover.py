"""Four-view render of the hand-over tracker rollout (new_hand_over_test): 3 scene angles + 1 hand close-up, 2x2 grid.
Scene: the two simulated G1s (C orange, H blue), their reference ghosts, the rolling table at its fitted pose, and a
cylinder standing in for the olive bottle. Everything is scaled by the retarget root scale (GMR scales the people's
roots about the world origin), so the objects stay in the robots' frame.

The bottle is NOT tracked yet: without --bottle_track the cylinder stands still on the table and is labelled as a
placeholder. With --bottle_track <npz with pos_w (T,3) [+ quat_w (T,4) wxyz], human-scale world, at the motion's fps
or the source fps given by --bottle_fps>, it follows that path instead.

Run in the supermimic env:
  cd supermimic && MUJOCO_GL=egl uv run python ../tools/render_g1_handover.py --qpos <qpos.npz> --motions <dir> \
      --table_obj <rolling_table.obj> --scale 0.815 --take 05
"""
import argparse, os, subprocess, numpy as np, mujoco
from PIL import Image, ImageDraw, ImageFont

R = os.path.dirname(os.path.abspath(__file__)) + '/..'
G1_XML = f'{R}/mjlab_research/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml'
ap = argparse.ArgumentParser()
ap.add_argument('--qpos', required=True); ap.add_argument('--motions', required=True); ap.add_argument('--take', default='05')
ap.add_argument('--table_obj', required=True); ap.add_argument('--scale', type=float, required=True, help='retarget root scale (g1_pair.npz root_scale)')
# rolling-table pose from the partner's silhouette fit (SESSION_NOTES.md, take_05), human-scale world, metres / degrees
ap.add_argument('--table_xy', type=float, nargs=2, default=[0.036, -0.672]); ap.add_argument('--table_yaw', type=float, default=29.4)
ap.add_argument('--table_dz', type=float, default=-0.018, help='height offset of the fitted table vs the scan')
ap.add_argument('--bottle_track', default=None); ap.add_argument('--bottle_fps', type=float, default=None)
ap.add_argument('--bottle_xy', type=float, nargs=2, default=None, help='placeholder spot (human-scale world); default: table point nearest C')
ap.add_argument('--bottle_r', type=float, default=0.036); ap.add_argument('--bottle_h', type=float, default=0.25)
ap.add_argument('--out', default=f'{R}/data/handover_renders'); ap.add_argument('--w', type=int, default=1280); ap.add_argument('--h', type=int, default=720)
ap.add_argument('--fps', type=int, default=25); ap.add_argument('--label', default='SuperMimic tracker')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
s = a.scale; W, H = a.w // 2, a.h // 2
TINT = {'C': (1.0, 0.62, 0.35), 'H': (0.45, 0.68, 1.0)}
Q = np.load(a.qpos); clips = list(Q['clips']); sim_names = list(Q['joint_names'])
tk = a.take; sl = {p: clips.index(f'take_{tk}_{p}') for p in 'CH'}
ref = {p: np.load(f'{a.motions}/take_{tk}_{p}.npz') for p in 'CH'}
T = int(Q['lens'][sl['C']]) - 2; alive = {p: int(Q['steps'][sl[p]]) for p in 'CH'}

# table placement in the robot frame
th = np.radians(a.table_yaw); c, sn = np.cos(th), np.sin(th)
t_xy = np.array(a.table_xy) * s; t_z = a.table_dz * s


def load_obj(path):
    V, F = [], []
    for l in open(path):
        if l.startswith('v '): V.append([float(x) for x in l.split()[1:4]])
        elif l.startswith('f '):
            ids = [int(x.split('/')[0]) - 1 for x in l.split()[1:]]
            F += [[ids[0], ids[i], ids[i + 1]] for i in range(1, len(ids) - 1)]   # fan-triangulate quads/ngons
    return np.array(V), np.array(F)


TV, TF = load_obj(a.table_obj); top_z = TV[:, 2].max() * s + t_z
TVw = TV * s; TVw[:, :2] = TVw[:, :2] @ np.array([[c, sn], [-sn, c]]) + t_xy; TVw[:, 2] += t_z   # rotate by yaw, place

# bottle: tracked path or a static placeholder on the table top
if a.bottle_track:
    B = np.load(a.bottle_track)   # pos_w / quat_w, or refine_bottle.py's bottle_traj.npz (pos, quat_wxyz, holder)
    bp = (B['pos_w'] if 'pos_w' in B.files else B['pos']) * s
    bq = B['quat_w'] if 'quat_w' in B.files else B['quat_wxyz'] if 'quat_wxyz' in B.files else np.tile([1, 0, 0, 0], (len(bp), 1))
    bfps = a.bottle_fps or (float(B['fps']) if 'fps' in B.files else 50.0)
    tb = np.arange(T) / 50.0; ts = np.arange(len(bp)) / bfps
    src = np.clip(np.round(tb * bfps).astype(int), 0, len(bq) - 1)
    bpos = np.stack([np.interp(tb, ts, bp[:, k]) for k in range(3)], 1); bquat = bq[src]
    holder = B['holder'][src] if 'holder' in B.files else None
    bottle_note = 'cylinder: tracked bottle path (reference, not simulated)'
else:
    if a.bottle_xy is not None: bxy = np.array(a.bottle_xy) * s
    else:   # table point nearest C's start position, 12 cm in from the edge
        pc = Q['qpos'][0, sl['C'], :2]; loc = (pc - t_xy) @ np.array([[c, -sn], [sn, c]])   # into table frame
        hx, hy = TV[:, 0].max() * s - 0.12, TV[:, 1].max() * s - 0.12
        bxy = np.clip(loc, [-hx, -hy], [hx, hy]) @ np.array([[c, sn], [-sn, c]]) + t_xy
    bpos = np.tile([*bxy, top_z], (T, 1)); bquat = np.tile([1., 0, 0, 0], (T, 1))
    bottle_note = 'cylinder: PLACEHOLDER (bottle not tracked yet)'; holder = None
HOLDER = {-1: 'on table', 0: 'C', 1: 'H', 2: 'C + H (pass)'}


def build():
    sp = mujoco.MjSpec(); sp.compiler.degree = False
    sp.visual.headlight.ambient = [0.35] * 3; sp.visual.headlight.diffuse = [0.5] * 3
    sp.visual.global_.offwidth = W; sp.visual.global_.offheight = H; sp.visual.quality.shadowsize = 4096
    sp.add_texture(name='grid', type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, rgb1=[0.9, 0.91, 0.92],
                   rgb2=[0.83, 0.85, 0.87], width=512, height=512, mark=mujoco.mjtMark.mjMARK_EDGE, markrgb=[0.6, 0.62, 0.65])
    sp.add_texture(name='sky', type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[0.95, 0.96, 0.98],
                   rgb2=[0.75, 0.8, 0.88], width=512, height=3072)
    m = sp.add_material(name='grid', texrepeat=[2, 2], texuniform=True, reflectance=0.0); m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = 'grid'
    sp.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], material='grid')
    sp.worldbody.add_light(pos=[1.5, -1.5, 4], dir=[-0.3, 0.3, -1], diffuse=[0.7] * 3, castshadow=True)
    for tag in ('C', 'H', 'gC', 'gH'):
        g = mujoco.MjSpec.from_file(G1_XML); f = sp.worldbody.add_frame(); f.attach_body(g.body('pelvis'), f'{tag}_', '')
    sp.add_mesh(name='table', uservert=TVw.ravel().tolist(), userface=TF.ravel().tolist())
    sp.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname='table', rgba=[0.72, 0.55, 0.36, 1], contype=0, conaffinity=0, group=2)
    b = sp.worldbody.add_body(name='bottle', mocap=True)
    b.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[a.bottle_r * s, a.bottle_h * s / 2, 0], pos=[0, 0, a.bottle_h * s / 2],
               rgba=[0.2, 0.7, 0.4, 1] if a.bottle_track else [0.2, 0.7, 0.4, 0.55], contype=0, conaffinity=0, group=2)
    model = sp.compile()
    for gi in range(model.ngeom):
        bn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[gi]) or ''; tag = bn.split('_')[0]
        if tag in ('C', 'H', 'gC', 'gH') and model.geom_group[gi] == 2:
            base = model.mat_rgba[model.geom_matid[gi]][:3] if model.geom_matid[gi] >= 0 else model.geom_rgba[gi][:3]
            t = np.array(TINT[tag[-1]]); model.geom_matid[gi] = -1
            model.geom_rgba[gi] = [*(0.55 * base + 0.45 * base.mean() * t * 1.3).clip(0, 1), 1] if tag in 'CH' else [*t, 0.22]
    return model


def qadr(model, tag, names):
    fj = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f'{tag}_floating_base_joint')]
    return fj, np.array([model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f'{tag}_{n}')] for n in names])


model = build(); data = mujoco.MjData(model)
adr = {p: qadr(model, p, sim_names) for p in 'CH'}; adr.update({'g' + p: qadr(model, 'g' + p, list(ref[p]['joint_names'])) for p in 'CH'})
WR = {p: [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'{p}_{side}_wrist_yaw_link') for side in ('left', 'right')] for p in 'CH'}
assert min(min(v) for v in WR.values()) >= 0, 'wrist body names not found in g1.xml'


def pose(t):
    data.qpos[:] = 0
    for p in 'CH':
        fj, ja = adr[p]; q = Q['qpos'][min(t, alive[p] - 1), sl[p]]
        if t >= alive[p]: q = q.copy(); q[2] = -10
        data.qpos[fj:fj + 7] = q[:7]; data.qpos[ja] = q[7:]
        fj, ja = adr['g' + p]; r = ref[p]; tr = min(t + 1, len(r['joint_pos']) - 1)
        data.qpos[fj:fj + 3] = r['root_pos_w'][tr]; data.qpos[fj + 3:fj + 7] = r['root_quat_w'][tr]; data.qpos[ja] = r['joint_pos'][tr]
    data.mocap_pos[0] = bpos[t]; data.mocap_quat[0] = bquat[t]
    mujoco.mj_kinematics(model, data)


# pass 1: hand focus = midpoint of the closest C-wrist / H-wrist pair (sim), smoothed
hand = np.zeros((T, 3)); pair = np.zeros((T, 3))
for t in range(T):
    pose(t); wc = data.xpos[WR['C']]; wh = data.xpos[WR['H']]
    dd = np.linalg.norm(wc[:, None] - wh[None], axis=-1); i, j = np.unravel_index(dd.argmin(), dd.shape)
    hand[t] = (wc[i] + wh[j]) / 2; pair[t] = (data.xpos[WR['C']].mean(0) + data.xpos[WR['H']].mean(0)) / 2
k = np.ones(25) / 25
smooth = lambda x: np.stack([np.convolve(np.pad(x[:, i], 12, mode='edge'), k, 'valid') for i in range(3)], 1)
hand_s = smooth(hand)
pc = Q['qpos'][:T, sl['C'], :3]; ph = Q['qpos'][:T, sl['H'], :3]
mid_s = smooth((pc + ph) / 2); dvec = (ph - pc)[:, :2].mean(0); az0 = np.degrees(np.arctan2(dvec[1], dvec[0])) - 90
dist_ch = np.linalg.norm(dvec)
VIEWS = [  # name, azimuth offset (deg), elevation, distance, look-at source
    ('side', 0, -14, 2.2 + dist_ch, 'mid'), ('other side', 180, -14, 2.2 + dist_ch, 'mid'),
    ('top / three-quarter', 45, -45, 2.0 + dist_ch, 'mid'), ('hands (closest C-H wrists)', 20, -25, 0.9, 'hand')]
font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 15) if os.path.exists('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') else ImageFont.load_default()
opt = mujoco.MjvOption(); opt.geomgroup[:] = [1, 0, 1, 0, 0, 0]
rnd = mujoco.Renderer(model, H, W); cams = []
for _ in VIEWS: cm = mujoco.MjvCamera(); cm.type = mujoco.mjtCamera.mjCAMERA_FREE; cams.append(cm)
out = f'{a.out}/take_{tk}_4view' + ('_bottle' if a.bottle_track else '') + '.mp4'
ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W * 2}x{H * 2}', '-r', str(a.fps), '-i', '-',
                       '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23', '-preset', 'medium', '-movflags', '+faststart', out], stdin=subprocess.PIPE)
stride = max(1, round(50 / a.fps))
for t in range(0, T, stride):
    pose(t); canvas = Image.new('RGB', (W * 2, H * 2))
    for v, ((name, daz, el, dist, src), cm) in enumerate(zip(VIEWS, cams)):
        la = hand_s[t] if src == 'hand' else [mid_s[t, 0], mid_s[t, 1], 0.55]
        cm.lookat[:] = la; cm.azimuth = az0 + daz; cm.elevation = el; cm.distance = dist
        rnd.update_scene(data, cm, opt); img = Image.fromarray(rnd.render()); dr = ImageDraw.Draw(img)
        dr.rectangle([0, 0, W, 24], fill=(255, 255, 255)); dr.text((8, 4), f'take_{tk}  t={t / 50:5.2f}s  {name}' + (f'   holder: {HOLDER[int(holder[t])]}' if holder is not None else ''), fill=(30, 30, 35), font=font)
        if v == 0: dr.text((8, H - 44), f'solid: {a.label} (sim)   ghost: reference', fill=(60, 60, 70), font=font)
        if v == 0: dr.text((8, H - 22), f'table: fitted pose   {bottle_note}', fill=(60, 60, 70), font=font)
        canvas.paste(img, ((v % 2) * W, (v // 2) * H))
    ff.stdin.write(np.asarray(canvas).tobytes())
ff.stdin.close(); ff.wait(); rnd.close()
print(out, T, 'frames; table top z', round(top_z, 3), '; bottle at', bpos[0].round(3), '(placeholder)' if not a.bottle_track else '', flush=True)
