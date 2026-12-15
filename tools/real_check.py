"""Real footage, no ground truth:  python tools/real_check.py -- shot.mp4 [out.jpg [solved.blend]]

Or start from a solve saved that way: python tools/real_check.py -- solved.blend out.jpg

Runs Auto-Track & Solve and Create 3D Scene as a user would, prints the result, and
writes a contact sheet: four frames across the shot with the floor grid and the example
cube drawn through the solved camera and lens. On a good solve they stay put on the
footage from frame to frame; drift or a tilted grid shows a bad one.
"""
import os, sys, time, json, importlib
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.dirname(os.path.abspath(ROOT)))
import bpy
import numpy as np
import cv2

args = sys.argv[sys.argv.index("--") + 1:]
mp4 = os.path.abspath(args[0])
out = args[1] if len(args) > 1 else os.path.splitext(mp4)[0] + "_check.jpg"
bpy.ops.wm.read_factory_settings()
addon = importlib.import_module(os.path.basename(os.path.abspath(ROOT)))
addon.register()
mod = lambda m: importlib.import_module(addon.__name__ + ".autosolve." + m)
U, tracks, solve, frames, snapshot, ctx, L = (mod("core.ui_preview"), mod("core.tracks"), mod("core.solve"),
                                             mod("core.frames"), mod("core.snapshot"), mod("core.blender_ctx"),
                                             mod("core.lens"))

if mp4.endswith(".blend"):  # a saved solve: skip tracking and solving
    bpy.ops.wm.open_mainfile(filepath=mp4)
    clip = bpy.data.movieclips[0]
    mp4 = bpy.path.abspath(clip.filepath)
    rep = {"valid": snapshot.camera_object(clip)[1].reconstruction.is_valid}
else:
    clip = bpy.data.movieclips.load(mp4)
    U._sync_scene_to_clip(bpy.context.scene, clip)
    t0 = time.time()
    state = {}
    side = os.environ.get("AUTOSOLVE_MAX_SIDE", "1920")  # as the add-on does; 0 = full size
    reader = frames.reader_for_clip(clip, max_side=int(side) or None)
    exclude = None
    if os.environ.get("AUTOSOLVE_MASK"):  # boxes to mask, see masks.excluder_from_boxes
        spec = json.load(open(os.environ["AUTOSOLVE_MASK"]))
        if "things" in spec:  # {"things": [[frame, [x0, y0, x1, y1]], ...]}: each drawn once, followed
            f = spec.get("scale", 1.0)
            plan = [{"frames": {t: np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float) * f},
                     "inverted": False, "follow": True} for t, (x0, y0, x1, y1) in spec["things"]]
            exclude = U.MaskJob(plan, frames.reader_for_clip(clip, max_side=mod("core.mask_follow").MAX_SIDE), reader)
        else:
            exclude = mod("core.masks").excluder_from_boxes(spec, reader)
    U._track_worker(reader, state, exclude)
    tracks.write_to_clip(state["result"], clip, prefix="AS", tracking_object=snapshot.camera_object(clip)[1])
    t1 = time.time()
    rep = solve.auto_solve(clip, log=lambda *a: None)
    t2 = time.time()
    cam_c = clip.tracking.camera
    summary = {"shot": os.path.basename(mp4), "size": list(clip.size), "frames": clip.frame_duration,
               "valid": rep["valid"], "error_px": round(rep.get("error", 0.0), 3), "focal": rep.get("focal"),
               "focal_mm": round(cam_c.focal_length, 2), "k1": round(cam_c.k1, 4),
               "tracks": len(snapshot.camera_object(clip)[1].tracks),
               "tracks_used": rep.get("tracks_used"), "track_s": round(t1 - t0, 1), "solve_s": round(t2 - t1, 1),
               "message": rep.get("message", "")}
    print("RESULT " + json.dumps(summary))
if not rep["valid"]:
    addon.unregister()
    sys.exit(0)

if len(args) > 2:  # the solve, before Create 3D Scene, to look into later
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(args[2]), copy=True)
with ctx.clip_editor(clip):
    bpy.ops.autosolve.setup_scene()
sc = bpy.context.scene
cube = next((o for o in sc.objects if o.type == "MESH" and o.name.startswith("Cube")), None)
W, H = clip.size
rec = snapshot.camera_object(clip)[1].reconstruction.cameras
picks = [rec[int(q * (len(rec) - 1))].frame for q in (0, 0.33, 0.66, 1.0)]

# The floor grid around the cube, 9 x 9 lines a cube's size apart.
c = np.array(cube.matrix_world.translation) if cube else np.zeros(3)
step = max(cube.dimensions) if cube else 1.0
g = np.arange(-4, 5) * step
grid = [((c[0] + a, c[1] + g[0], 0), (c[0] + a, c[1] + g[-1], 0)) for a in g] + \
       [((c[0] + g[0], c[1] + a, 0), (c[0] + g[-1], c[1] + a, 0)) for a in g]
edges = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))

cap = cv2.VideoCapture(mp4)
tiles = []
for f in picks:
    sc.frame_set(f)
    lc = L.from_blender(sc, clip)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f - clip.frame_start)
    ok, img = cap.read()
    if not ok:
        img = np.zeros((H, W, 3), np.uint8)
    px = lambda P: [(int(round(x)), int(round(H - y))) if np.isfinite(x) else None for x, y in lc.project(np.array(P))]

    def seg(a, b, color, w):
        # Draw in pieces so the lens curve shows on long lines.
        pts = px(np.linspace(a, b, 24))
        for p, q in zip(pts[:-1], pts[1:]):
            if p and q:
                cv2.line(img, p, q, color, w, cv2.LINE_AA)
    for a, b in grid:
        seg(a, b, (255, 200, 60), 1)
    if cube:
        M = np.array(cube.matrix_world)
        V = np.array([tuple(v) for v in cube.bound_box]) @ M[:3, :3].T + M[:3, 3]
        for i, j in edges:
            seg(V[i], V[j], (60, 60, 255), 2)
    cv2.putText(img, f"frame {f}", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    tiles.append(img)
scale = 640 / max(W, H)
tiles = [cv2.resize(t, (int(W * scale), int(H * scale))) for t in tiles]
sheet = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
cv2.imwrite(out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
print("SHEET " + out)
addon.unregister()
