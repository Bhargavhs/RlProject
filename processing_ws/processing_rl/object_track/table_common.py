"""Pedestal table model (object_scans/table/table.obj) for silhouette fitting.

Axis convention: the mesh is Y-up; the table object frame is the mesh frame converted to Z-up by a +90 deg rotation
about x: p_obj = (x_mesh, -z_mesh, y_mesh). So +x = long side of the top (0.851 m), +y = depth (0.575 m), +z = up,
origin = mesh origin (centre of the top in x, floor level z=0; the footprint spans y -0.297..0.277).
Height: the columns telescope, so a top offset dh (m) can be fitted: top parts (wood top, plates, screws) and the
upper column vertices (mesh y > 0.45) move by +dh in z. T_world_obj maps object -> world; dh is reported separately.
"""
import cv2, numpy as np
from bt_common import WS, project, TABLE

if TABLE == 'rolling':   # long folding table on casters (new_hand_over_test etc.): fixed height, dh only absorbs a small floor error
    TABLE_OBJ = f'{WS}/multiagent-data-processing/processing_rl/object_scans/rolling_table/rolling_table.obj'
    TOP_PARTS = ('Rounded_maple_tabletop', 'Left_tabletop_mounting', 'Right_tabletop_mounting', 'Steel_channel')
    SKIP = ('fastener', 'hub', 'brake', 'swivel', 'pin', 'paddle', 'clamp', 'axle', 'housing', 'Cap', 'cap')
    BIG_PARTS = ('Rounded_maple_tabletop', 'Left_front_bent', 'Left_rear_bent', 'Right_front_bent', 'Right_rear_bent', 'Continuous_bent')
    COLUMN_PREFIX, DH_MAX = '__none__', 0.03
else:
    TABLE_OBJ = f'{WS}/multiagent-data-processing/processing_rl/object_scans/table/table.obj'
    TOP_PARTS = ('wood_top', 'plate', 'screw')
    SKIP = ('screw', 'hub', 'brake', 'swivel')       # too small to matter for silhouettes
    BIG_PARTS = ('wood_top', 'column', 'foot_bar')
    COLUMN_PREFIX, DH_MAX = 'column', 0.25


def load_parts():
    parts, cur = {}, None
    for l in open(TABLE_OBJ):
        if l.startswith('o '): cur = l.split()[1]; parts[cur] = []
        elif l.startswith('v '):
            x, y, z = map(float, l.split()[1:4]); parts[cur].append((x, -z, y))
    return {k: np.array(v) for k, v in parts.items() if len(v)}


PARTS = load_parts()


def parts_posed(T, dh=0.0, skip_small=True):
    out = {}
    for k, V in PARTS.items():
        if skip_small and any(s in k for s in SKIP): continue
        V = V.copy()
        if any(k.startswith(p) for p in TOP_PARTS): V[:, 2] += dh
        elif k.startswith(COLUMN_PREFIX): V[V[:, 2] > 0.45, 2] += dh
        out[k] = V @ T[:3, :3].T + T[:3, 3]
    return out


def render(cam, T, dh, shape, scale, offset=(0, 0)):
    """Union of per-part convex hulls (parts are convex primitives). shape=(h,w) at `scale`, offset in full-res px."""
    m = np.zeros(shape, np.uint8)
    for k, X in parts_posed(T, dh).items():
        u, d = project(cam, X)
        if (d < 0.2).any(): continue
        u = (u - offset) * scale
        cv2.fillConvexPoly(m, cv2.convexHull(u.astype(np.float32)).astype(np.int32), 1)
    return m.astype(bool)


def table_edges(T, dh=0.0):
    """3D line segments (bbox edges of the big parts) for overlays."""
    segs = []
    for k, X in parts_posed(np.eye(4), dh).items():
        if not any(k.startswith(p) for p in BIG_PARTS): continue
        lo, hi = X.min(0), X.max(0)
        C = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        C = C @ T[:3, :3].T + T[:3, 3]
        for i in range(8):
            for j in range(i + 1, 8):
                if bin(i ^ j).count('1') == 1: segs.append((C[i], C[j]))
    return segs


def make_T(x, y, yaw):
    c, s = np.cos(yaw), np.sin(yaw); T = np.eye(4); T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]; T[:3, 3] = [x, y, 0]; return T
