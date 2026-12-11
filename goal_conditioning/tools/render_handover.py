"""Render a two-G1 bottle handover (SM_DEX recordings): simulated robots with their recorded finger joints, the
simulated bottle (teal) and the reference bottle (translucent green), the static table boxes; a wide view and a
close-up that follows the bottle, side by side.

  MUJOCO_GL=egl python tools/render_handover.py data/handover_rl take_03 out.mp4 --sim PREFIX_a0.npz PREFIX_a1.npz [--ref_only]
"""

import argparse
import os
import re
import subprocess
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
_NV_EGL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docker", "10_nvidia.json")
if os.path.exists(_NV_EGL):
    os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", os.path.abspath(_NV_EGL))
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
os.environ.setdefault("SM_HAND", "inspire")
from supermimic.robot import G1_JOINT_NAMES, HAND_ACT_NAMES, HAND_MIMIC  # noqa: E402

COLORS = ("0.35 0.55 0.9 1", "0.9 0.45 0.35 1")


def scene_xml(mjcf, r, hh, static, n, tapes=()):
    xml = open(mjcf).read()
    xml = re.sub(r'meshdir="[^"]*"', 'meshdir="' + os.path.join(ROOT, "data", "g1_description") + '/"', xml)
    body = xml[xml.index('<body name="pelvis"') : xml.index("</worldbody>")]
    xml = xml.replace(body, "")
    robots = ""
    for i in range(n):
        b = re.sub(r' name="([^"]+)"', rf' name="r{i}_\1"', body)
        b = re.sub(r'(<geom[^>]*contype="0"[^>]*?)rgba="[^"]*"', rf'\1rgba="{COLORS[i % 2]}"', b)
        b = re.sub(r'<geom name="r\d+_[^"]*_col"[^>]*/>', "", b)
        robots += b
    table = ""
    for k, row in enumerate(static):
        p, q, he = row[0:3], row[3:7], row[7:10]
        table += (f'<geom name="tab{k}" type="box" pos="{p[0]} {p[1]} {p[2]}" quat="{q[0]} {q[1]} {q[2]} {q[3]}" '
                  f'size="{he[0]} {he[1]} {he[2]}" rgba="0.75 0.6 0.42 1" contype="0" conaffinity="0"/>')
    shape, hull_asset = f'type="cylinder" size="{r} {hh}"', ""
    if os.environ.get("SM_OBJ_HULL"):  # the simulator's scanned bottle hull (supermimic/multi_env.py hull_usd), both bottles
        hd = np.load(os.environ["SM_OBJ_HULL"])
        hull_asset = (f'<mesh name="obj_hull" vertex="{" ".join(f"{x:.5f}" for x in hd["verts"].reshape(-1))}" '
                      f'face="{" ".join(str(int(i)) for i in hd["faces"].reshape(-1))}"/>')
        shape = 'type="mesh" mesh="obj_hull"'
    ref_shape = shape
    tape_xml = ""
    for (cx, cy, cz, yaw), rgba in tapes:  # square tape marks (10 cm outline, 1.5 cm strips) flat on the tabletop
        c_, s_ = np.cos(yaw), np.sin(yaw)
        for ox, oy, sx, sy in ((0.0425, 0, 0.0075, 0.05), (-0.0425, 0, 0.0075, 0.05), (0, 0.0425, 0.05, 0.0075), (0, -0.0425, 0.05, 0.0075)):
            tape_xml += (f'<geom type="box" pos="{cx + c_ * ox - s_ * oy} {cy + s_ * ox + c_ * oy} {cz}" euler="0 0 {yaw}" size="{sx} {sy} 0.0006" '
                         f'rgba="{rgba}" contype="0" conaffinity="0"/>')
    obj_geoms = f'<geom {shape} rgba="0.1 0.6 0.65 1" contype="0" conaffinity="0"/>'
    vis = os.environ.get("SM_OBJ_VISUAL")
    if vis:  # the textured scan for the simulated bottle (tools/bottle_visual.py); the reference stays a translucent ghost
        vis = os.path.abspath(vis)
        hull_asset += (f'<texture name="coat" type="2d" file="{vis}/olive_coat.png"/><material name="coat" texture="coat" specular="0.3" shininess="0.3"/>'
                       f'<material name="steel" rgba="0.72 0.73 0.75 1" specular="0.8" shininess="0.8" reflectance="0.2"/>'
                       f'<material name="seam" rgba="0.05 0.05 0.05 1"/>'
                       + "".join(f'<mesh name="vis_{k}" file="{vis}/{k}.obj" inertia="shell"/>' for k in ("coat", "steel", "seam")))
        if hull_asset.startswith("<mesh name=\"obj_hull\""):  # ghost 3% larger: no flicker where it coincides with the bottle
            hull_asset += hull_asset[: hull_asset.index("/>")].replace('name="obj_hull"', 'name="obj_hull_ref" scale="1.03 1.03 1.01"', 1) + "/>"
            ref_shape = 'type="mesh" mesh="obj_hull_ref"'
        obj_geoms = "".join(f'<geom type="mesh" mesh="vis_{k}" material="{k}" contype="0" conaffinity="0" group="1" mass="0"/>' for k in ("coat", "steel", "seam"))
    scene = f"""
    <light pos="0 0 6" dir="0 0 -1" directional="true" diffuse="0.8 0.8 0.8"/>
    <geom name="floor" type="plane" size="0 0 0.05" material="grid" contype="0" conaffinity="0"/>
    {table}
    {tape_xml}
    <body name="obj" mocap="true">{obj_geoms}</body>
    <body name="obj_ref" mocap="true"><geom {ref_shape} rgba="0.3 0.85 0.3 0.25" contype="0" conaffinity="0"/></body>
    """
    xml = xml.replace("</worldbody>", robots + scene + "</worldbody>")
    xml = re.sub(r"\s*<actuator>.*?</actuator>", "", xml, flags=re.S)
    xml = re.sub(r"\s*<contact>.*?</contact>", "", xml, flags=re.S)
    assets = """
    <texture name="grid" type="2d" builtin="checker" rgb1="0.92 0.93 0.94" rgb2="0.80 0.82 0.85" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="8 8" reflectance="0.1"/>
    """ + hull_asset
    return xml.replace("<asset>", '<visual><global offwidth="1280" offheight="720"/><quality shadowsize="4096"/></visual>\n  <asset>' + assets, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref_dir")
    ap.add_argument("take")
    ap.add_argument("out")
    ap.add_argument("--sim", nargs="+", default=None)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--w", type=int, default=640)
    ap.add_argument("--h", type=int, default=540)
    ap.add_argument("--title", default="")
    ap.add_argument("--tape", action="store_true", help="square tape marks at the reference bottle's start (blue) and goal (green)")
    ap.add_argument("--azim_offset", type=float, default=0.0, help="rotate both views about the vertical axis (deg), e.g. 180 for the opposite side")
    a = ap.parse_args()
    refs = [dict(np.load(os.path.join(a.ref_dir, f"a{k}", f"{a.take}.npz"))) for k in range(2)]
    sims = [dict(np.load(f)) for f in a.sim] if a.sim else None
    r, hh = [float(x) for x in refs[0]["object_dims"]]
    static = refs[0]["static_boxes"]
    from supermimic.robot import MJCF_PATH

    mjcf = MJCF_PATH
    tapes = []
    if a.tape:  # start (blue) / goal (green) marks under the reference bottle's first / last position, on the tabletop
        top = static[0]
        ztop = float(top[2] + top[9]) + 0.0007
        yaw = 2 * np.arctan2(top[6], top[3])
        for fr_, rgba in ((0, "0.15 0.35 0.95 1"), (-1, "0.1 0.75 0.25 1")):
            bp_ = refs[0]["box_pos_w"][fr_]
            tapes.append(((float(bp_[0]), float(bp_[1]), ztop, float(yaw)), rgba))
    model = mujoco.MjModel.from_xml_string(scene_xml(mjcf, r, hh, static, 2, tapes))
    model.vis.headlight.ambient[:] = 0.45
    model.vis.headlight.diffuse[:] = 0.55
    data = mujoco.MjData(model)
    adr = lambda i, names: np.array([model.jnt_qposadr[model.joint(f"r{i}_{n}").id] for n in names], dtype=int)  # noqa: E731
    mimic_names = [m for m, _, _ in HAND_MIMIC]
    ren = mujoco.Renderer(model, a.h, a.w)
    wide, close = mujoco.MjvCamera(), mujoco.MjvCamera()
    wide.distance, wide.azimuth, wide.elevation = 3.0, 110.0 + a.azim_offset, -18.0
    close.distance, close.azimuth, close.elevation = 0.6, 200.0, -10.0
    font = ImageFont.load_default(size=20)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{2 * a.w}x{a.h}",
                           "-r", str(a.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", a.out], stdin=subprocess.PIPE)  # fmt: skip
    T = refs[0]["joint_pos"].shape[0]
    if sims:
        T = min([T] + [S["root_p"].shape[0] for S in sims])
    for t in range(0, T, int(round(50 / a.fps))):
        fr = int(sims[0]["f"][t, 0]) if sims else t
        for i in range(2):
            root = model.jnt_qposadr[model.joint(f"r{i}_floating_base_joint").id]
            if sims:
                S = sims[i]
                data.qpos[root : root + 3] = S["root_p"][t, 0]
                data.qpos[root + 3 : root + 7] = S["root_quat"][t, 0]
                q = S["q"][t, 0]
                qa = q[29:29 + len(HAND_ACT_NAMES)]
            else:
                data.qpos[root : root + 3] = refs[i]["body_pos_w"][t, 0]
                data.qpos[root + 3 : root + 7] = refs[i]["body_quat_w"][t, 0]
                q = refs[i]["joint_pos"][t]
                qa = refs[i]["hand_q"][t]
            data.qpos[adr(i, G1_JOINT_NAMES)] = q[:29]
            data.qpos[adr(i, HAND_ACT_NAMES)] = qa
            data.qpos[adr(i, mimic_names)] = [k * qa[p] for _, p, k in HAND_MIMIC]
        bp, bq = (sims[0]["box_p"][t, 0], sims[0]["box_quat"][t, 0]) if sims else (refs[0]["box_pos_w"][t], refs[0]["box_quat_w"][t])
        data.mocap_pos[0], data.mocap_quat[0] = bp, bq
        data.mocap_pos[1], data.mocap_quat[1] = refs[0]["box_pos_w"][fr], refs[0]["box_quat_w"][fr]
        mujoco.mj_kinematics(model, data)
        wide.lookat[:] = [bp[0], bp[1], 0.7]
        close.lookat[:] = bp
        # close-up from the side, perpendicular to the line between the two robots (not blocked by their heads)
        r0 = data.xpos[model.body("r0_pelvis").id]; r1 = data.xpos[model.body("r1_pelvis").id]
        close.azimuth = float(np.degrees(np.arctan2(r1[1] - r0[1], r1[0] - r0[0]))) + 90.0 + a.azim_offset
        imgs = []
        for cam in (wide, close):
            ren.update_scene(data, camera=cam)
            imgs.append(ren.render())
        img = Image.fromarray(np.concatenate(imgs, 1))
        dr = ImageDraw.Draw(img)
        hw = [refs[k]["hand_weight"][fr] for k in range(2)]
        who = "+".join(n for k, n in enumerate(("robot0(C)", "robot1(H)")) if hw[k].max() > 0.5) or "none"
        label = f"{a.title} {a.take} t={t * 0.02:5.2f}s  ref holder: {who}  " + ("sim" if sims else "reference")
        bb = dr.textbbox((12, 10), label, font=font)
        dr.rectangle((bb[0] - 6, bb[1] - 4, bb[2] + 6, bb[3] + 4), fill=(255, 255, 255))
        dr.text((12, 10), label, fill=(20, 20, 20), font=font)
        ff.stdin.write(np.asarray(img).tobytes())
    ff.stdin.close()
    ff.wait()
    print("wrote", a.out)


if __name__ == "__main__":
    main()
