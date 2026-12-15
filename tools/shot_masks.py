"""Masks for the moving objects in benchmark shots, as a user would draw them:

    python tools/shot_masks.py -- <shots_dir> [--every N] [shot_name ...]

Rebuilds each shot's scene from its seed (gen_shots.py), projects every moving box
through the true camera and writes <shot>_mask.json: per frame, a rectangle around
each mover in view, grown by 8 px. --every N keeps only every N-th frame's boxes, like a
user keying a mask every N frames (each frame then takes the nearest key). Shots
without movers are skipped. `AUTOSOLVE_USE_MASKS=1 tools/bench.py` then tracks with
these masks.
"""
import sys, os, json, math
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import bpy
from mathutils import Vector
import gen_shots as G

args = sys.argv[sys.argv.index("--") + 1:]
out_dir = args[0]
every = int(args[args.index("--every") + 1]) if "--every" in args else 1
names = [a for a in args[1:] if not a.startswith("--") and not a.isdigit()]
GROW = 8

for name, spec in list(G.SHOTS.items()) + list(G.LONG.items()):
    gt_path = os.path.join(out_dir, f"{name}_gt.json")
    if (names and name not in names) or not os.path.exists(gt_path):
        continue
    s = dict(G.DEFAULT, **spec)
    if not s["movers"]:
        continue
    gt = json.load(open(gt_path))
    W, H, n = gt["width"], gt["height"], s["frames"]
    f_px = gt["lens"] / gt["sensor_width"] * W
    sc, _ = G.build_scene(s, n)
    movers = [o for o in sc.objects if o.active_material and o.active_material.name.startswith("mover")]
    keys, by_mover = {}, {}
    for f in range(1, n + 1, every):
        sc.frame_set(f)
        w2c = np.linalg.inv(np.array(gt["frames"][str(f)]))
        boxes = []
        for mi, o in enumerate(movers):
            corners = np.array([list(o.matrix_world @ Vector(c)) + [1.0] for c in o.bound_box])
            p = (w2c @ corners.T).T[:, :3]
            if (p[:, 2] > -0.05).any():  # partly behind the camera: skip, rare in these paths
                continue
            u = W / 2 + f_px * p[:, 0] / -p[:, 2]
            v = H / 2 - f_px * p[:, 1] / -p[:, 2]
            x0, x1, y0, y1 = u.min() - GROW, u.max() + GROW, v.min() - GROW, v.max() + GROW
            if x1 < 0 or y1 < 0 or x0 > W or y0 > H:
                continue
            box = [round(float(x0), 1), round(float(y0), 1), round(float(x1), 1), round(float(y1), 1)]
            boxes.append(box)
            by_mover.setdefault(str(mi), {})[str(f - 1)] = box
        keys[str(f - 1)] = boxes
    out = os.path.join(out_dir, f"{name}_mask.json")
    json.dump({"scale": 1.0, "keys": keys, "every": every, "movers": by_mover}, open(out, "w"))
    print(f"{name}: {len(movers)} movers, {len(keys)} keys -> {out}")
