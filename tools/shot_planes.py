"""True plane corners for benchmark shots, to score plane tracking:

    python tools/shot_planes.py -- <shots_dir> [shot_name ...]

Rebuilds each shot's scene from its seed (gen_shots.py) and picks one flat surface: the
face of a still box that is in view, facing the camera, on the most frames (the largest
on ties). Its four corners, projected through the true camera, are written per frame
to <shot>_plane.json. Shots with lens distortion are skipped: their surfaces aren't
related by a homography until the distortion is undone. `tools/plane_bench.py` then
tracks the face from its middle frame and scores the corners.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import bpy
from mathutils import Vector
import gen_shots as G

args = sys.argv[sys.argv.index("--") + 1:]
out_dir = args[0]
names = args[1:]
MIN_AREA = 3000  # px^2: smaller faces are too small to place corners on


def faces(o):
    """The cube's six faces, as 4 world-space corners each (in order around the face)."""
    me = o.data
    for poly in me.polygons:
        yield o, np.array([list(o.matrix_world @ me.vertices[i].co) for i in poly.vertices])


GRID = np.array([(u, v) for u in np.linspace(0.02, 0.98, 6) for v in np.linspace(0.02, 0.98, 6)])


def unblocked(sc, obj, q, eye):
    """Nothing in front of the face: rays from the camera to points spread over it
    reach the face itself."""
    dg = bpy.context.evaluated_depsgraph_get()
    for u, v in GRID:
        p = q[0] + u * (q[1] - q[0]) + v * (q[3] - q[0])
        d = p - eye
        hit, loc, _, _, ob, _ = sc.ray_cast(dg, Vector(eye), Vector(d / np.linalg.norm(d)))
        if not hit or ob.name != obj.name or np.linalg.norm(np.array(loc) - p) > 1e-3:
            return False
    return True


def area(q):
    x, y = q[:, 0], q[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


for name, spec in list(G.SHOTS.items()) + list(G.LONG.items()):
    gt_path = os.path.join(out_dir, f"{name}_gt.json")
    if (names and name not in names) or not os.path.exists(gt_path):
        continue
    s = dict(G.DEFAULT, **spec)
    gt = json.load(open(gt_path))
    if gt.get("k1") or gt.get("k2"):
        continue
    W, H, n = gt["width"], gt["height"], s["frames"]
    f_px = gt["lens"] / gt["sensor_width"] * W
    sc, _ = G.build_scene(s, n)
    boxes = [o for o in sc.objects if o.type == "MESH" and len(o.data.polygons) == 6
             and not (o.active_material and o.active_material.name.startswith("mover"))]
    cands = [fq for o in boxes for fq in faces(o)]
    seen = [dict() for _ in cands]
    for f in range(1, n + 1):
        sc.frame_set(f)
        c2w = np.array(gt["frames"][str(f)])
        w2c, eye = np.linalg.inv(c2w), c2w[:3, 3]
        for k, (obj, q) in enumerate(cands):
            p = (w2c @ np.c_[q, np.ones(4)].T).T[:, :3]
            if (p[:, 2] > -0.1).any():
                continue
            normal = np.cross(q[1] - q[0], q[2] - q[0])
            if np.dot(normal, eye - q.mean(0)) <= 0:
                continue  # seen from behind
            uv = np.c_[W / 2 + f_px * p[:, 0] / -p[:, 2], H / 2 - f_px * p[:, 1] / -p[:, 2]]
            if uv.min() < 0 or uv[:, 0].max() > W or uv[:, 1].max() > H or area(uv) < MIN_AREA:
                continue
            if not unblocked(sc, obj, q, eye):
                continue  # something in front of it (a user places corners on what they see)
            seen[k][f - 1] = uv
    # The longest run of frames in view, largest face on ties.
    def run(d):
        best, cur = [], []
        for t in range(n):
            cur = cur + [t] if t in d else []
            best = cur if len(cur) > len(best) else best
        return best
    k = max(range(len(cands)), key=lambda k: (len(run(seen[k])), np.median([area(v) for v in seen[k].values()]) if seen[k] else 0))
    frames = run(seen[k])
    if len(frames) < 10:
        print(f"{name}: no face in view on 10 frames running, skipped")
        continue
    out = os.path.join(out_dir, f"{name}_plane.json")
    json.dump({"frames": {str(t): np.round(seen[k][t], 2).tolist() for t in frames}}, open(out, "w"))
    a = np.median([area(seen[k][t]) for t in frames])
    print(f"{name}: face in view on frames {frames[0]}-{frames[-1]}, median {a:.0f} px^2 -> {out}")
